"""Render the frozen survey tapes as individual clips and four split/route compilations."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import matplotlib
import numpy as np
from PIL import Image, ImageDraw

from benchmark import MANIFEST, ROOT, survey
from navigation import Dino, HabitatRoom
from visualize import feature_rgb, fit_feature_colors, font, write_video


SIZE = (1280, 720)
FPS = 6
PANEL = 392
X = (28, 444, 860)
INK, MUTED, ACCENT = '#edf3f4', '#aab9c5', '#62deca'
DEPTH_LUT = matplotlib.colormaps['cividis'](np.linspace(0, 1, 256), bytes=True)[:, :3]
LABEL = {'F': 'Forward   0.15 m', 'L': 'Turn left   15°', 'R': 'Turn right   15°', None: 'Survey origin'}
typeface = lru_cache(None)(font)


def validation_colors(env, episodes, encoder):
    samples = []
    for episode in episodes:
        if episode['split'] == 'val':
            for index, (_, rgb, _) in enumerate(survey(env, episode)):
                if index % 4 == 0:
                    patches, _ = encoder(rgb)
                    samples.append(patches[::2, ::2].reshape(-1, patches.shape[-1]))
    return fit_feature_colors(np.concatenate(samples))


class FloorPlan:
    """MP3D floor polygons in scan XY, which maps to Habitat world (x, -z)."""

    def __init__(self, house):
        floors = {}
        for line in house.read_text().splitlines():
            fields = line.split()
            if fields and fields[0] == 'V' and fields[3] == 'F':
                floors.setdefault(fields[2], []).append([float(v) for v in fields[4:6]])
        points = np.concatenate(list(floors.values()))
        self.center = (points.min(0) + points.max(0)) / 2
        self.scale = min(np.array([250, 118]) / np.ptp(points, axis=0))
        self.base = Image.new('RGB', (264, 132), '#151e27')
        draw = ImageDraw.Draw(self.base)
        for polygon in floors.values():
            draw.polygon([self.pixel(p) for p in polygon], fill='#293643', outline='#546574')

    def pixel(self, xy):
        p = (xy - self.center) * self.scale
        return (round(132 + p[0]), round(66 - p[1]))

    def render(self, trail, start, goal):
        image = self.base.copy()
        draw = ImageDraw.Draw(image)
        if len(trail) > 1:
            draw.line(trail, fill=ACCENT, width=3)
        x, y = start
        draw.rectangle((x-3, y-3, x+3, y+3), fill='#fff')
        x, y = goal
        draw.polygon([(x,y-5), (x+5,y), (x,y+5), (x-5,y)], fill='#ffbe74')
        x, y = trail[-1]
        draw.ellipse((x-4, y-4, x+4, y+4), fill=ACCENT, outline='#0a1319')
        return image


def caption(draw, xy, words, size=18, fill=INK, anchor='la'):
    draw.text(xy, words, font=typeface(size), fill=fill, anchor=anchor)


def episode_frames(env, episode, encoder, colors, floor, room_names):
    start, _ = env.reset(episode['start'])
    sx, _, sz = env.position()
    start_pixel = floor.pixel([sx, -sz])
    goal, _ = env.reset(episode['goal'])
    gx, _, gz = env.position()
    goal_pixel = floor.pixel([gx, -gz])
    total = len(episode['survey']) + 1
    start_id, goal_id = episode['start_room'], episode['goal_room']
    source, target = room_names[start_id], room_names[goal_id]
    title = source if start_id == goal_id else f'{source}  →  {target}'
    kind = 'WITHIN ROOM' if start_id == goal_id else 'ACROSS ROOMS'
    split = {'val': 'VALIDATION', 'test': 'HELD-OUT TEST'}[episode['split']]

    base = Image.new('RGB', SIZE, '#10171e')
    draw = ImageDraw.Draw(base)
    caption(draw, (28, 15), 'MATTERPORT3D   /   SURVEY REPLAY', 16, ACCENT)
    caption(draw, (28, 40), title, 36)
    caption(draw, (1252, 17), f'{split}   /   {kind}', 16, ACCENT, 'ra')
    caption(draw, (1252, 49), f"{episode['id']}    ·    {episode['along_survey_m']:.2f} m along survey",
            20, MUTED, 'ra')
    for x, label in zip(X, ['RGB camera', 'Metric depth', 'DINOv2 patch features']):
        caption(draw, (x, 100), label, 21)
    caption(draw, (28, 531), '224 × 224 RGB-D sensor', 16, MUTED)
    bar = Image.fromarray(DEPTH_LUT[None, :, :]).resize((182, 9))
    base.paste(bar, (486, 541))
    caption(draw, (444, 531), '0 m', 16, MUTED)
    caption(draw, (677, 531), '6+ m', 16, MUTED)
    caption(draw, (860, 531), 'Shared PCA colors   ·   16 × 16 patches', 16, MUTED)
    draw.line((28, 565, 1252, 565), fill='#34434f')
    for x, view, label in [(444, start, 'NAVIGATION START'), (648, goal, 'HELD-OUT GOAL')]:
        caption(draw, (x, 574), label, 15, MUTED)
        base.paste(Image.fromarray(view).resize((108, 108), Image.Resampling.BILINEAR), (x, 599))
    for y, label, color in [(600, 'Nav. start', '#fff'), (633, 'Survey cam.', ACCENT), (666, 'Goal', '#ffbe74')]:
        draw.rectangle((1140, y+5, 1147, y+12), fill=color)
        caption(draw, (1158, y), label, 16, MUTED)

    trail = []
    for index, (action, rgb, depth) in enumerate(survey(env, episode)):
        if np.array_equal(goal, rgb) or np.array_equal(start, rgb):
            raise ValueError(f"Survey contains a navigation endpoint image in {episode['id']}")
        patches, _ = encoder(rgb)
        valid = np.isfinite(depth) & (depth > 0)
        bins = (np.clip(np.where(valid, depth, 0) / 6, 0, 1) * 255).astype(np.uint8)
        depth_image = DEPTH_LUT[bins]
        depth_image[~valid] = 0
        frame = base.copy()
        views = (rgb, depth_image, feature_rgb(patches, **colors))
        for x, view, resampling in zip(X, views, (Image.Resampling.BILINEAR,
                                                Image.Resampling.NEAREST, Image.Resampling.NEAREST)):
            frame.paste(Image.fromarray(view).resize((PANEL, PANEL), resampling), (x, 132))
        x, _, z = env.position()
        trail.append(floor.pixel([x, -z]))
        frame.paste(floor.render(trail, start_pixel, goal_pixel), (860, 580))
        draw = ImageDraw.Draw(frame)
        caption(draw, (28, 590), f'OBSERVATION   {index + 1} / {total}', 16, MUTED)
        caption(draw, (28, 619), LABEL[action], 27)
        draw.rectangle((28, 674, 420, 679), fill='#34434f')
        draw.rectangle((28, 674, 28 + round(391 * (index + 1) / total), 679), fill=ACCENT)
        yield frame
        if index in (0, total - 1):
            for _ in range(FPS // 2):
                yield frame


def join_clips(directory, name, episodes):
    # Concat identical H.264 streams without a second lossy encode.
    clips = [directory / e['split'] / (e['id'] + '.mp4') for e in episodes]
    with TemporaryDirectory(dir=directory) as scratch:
        playlist = Path(scratch) / 'clips.txt'
        playlist.write_text(''.join(f"file '../{p.parent.name}/{p.name}'\n" for p in clips))
        output = directory / (name + '.mp4')
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-v', 'error', '-n',
                        '-f', 'concat', '-safe', '0', '-i', str(playlist), '-c', 'copy',
                        '-movflags', '+faststart', str(output)], check=True)
    expected = sum(len(e['survey']) + 1 + 2 * (FPS // 2) for e in episodes)
    count, _ = imageio_ffmpeg.count_frames_and_secs(str(output))
    if count != expected:
        raise RuntimeError(f'{output}: expected {expected} frames, decoded {count}')
    print(f'{output.name}: verified {count} frames', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/benchmark_videos_resampled')
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    args = parser.parse_args()
    output = args.output
    if output.exists() and any(output.iterdir()):
        parser.error('Choose a fresh output directory.')
    manifest = json.loads(args.manifest.read_text())
    episodes = manifest['episodes']
    data = ROOT / 'data/mp3d_example'
    scene = data / manifest['scene'] / (manifest['scene'] + '.glb')
    floor = FloorPlan(scene.with_suffix('.house'))
    encoder = Dino()
    env = HabitatRoom(scene, manifest['floor_height'], data / 'mp3d.scene_dataset_config.json')
    try:
        familiar = {'tv': 'TV room', 'familyroom/lounge': 'Family room', 'entryway/foyer/lobby': 'Entryway'}
        regions = env.sim.semantic_scene.regions
        names = {int(r.id.split('_')[-1]): familiar.get(r.category.name(), r.category.name().capitalize())
                 for r in regions}
        colors = validation_colors(env, episodes, encoder)
        for episode in episodes:
            path = output / episode['split'] / (episode['id'] + '.mp4')
            path.parent.mkdir(parents=True, exist_ok=True)
            frames = episode_frames(env, episode, encoder, colors, floor, names)
            result = write_video(path, frames, SIZE, FPS)
            print(f"{path.name}: verified {result['frames']} frames", flush=True)
    finally:
        env.close()
    for split in ('val', 'test'):
        for group in ('short', 'long'):
            subset = [e for e in episodes if e['split'] == split and e['group'] == group]
            join_clips(output, f'{split}-{group}', subset)


if __name__ == '__main__':
    main()
