"""Export RGB/DINO panels and videos from a completed navigation run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size):
    """Use Matplotlib's bundled font so Linux system fonts are not required."""
    path = Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def load_arrays(path, keys=None):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in (keys or archive.files)}


def write_video(path, frames, size, fps):
    """Encode, close, then decode every frame to check the exported video."""
    writer = imageio_ffmpeg.write_frames(
        str(path), size, fps=fps, codec='libx264', pix_fmt_in='rgb24',
        pix_fmt_out='yuv420p', quality=8, macro_block_size=1,
        ffmpeg_log_level='error',
    )
    count = 0
    try:
        writer.send(None)
        for frame in frames:
            array = np.asarray(frame, dtype=np.uint8)
            if array.shape != (size[1], size[0], 3):
                raise ValueError(f'Unexpected frame shape {array.shape}; expected {size}')
            writer.send(np.ascontiguousarray(array))
            count += 1
    finally:
        writer.close()
    if count == 0:
        raise ValueError(f'No frames supplied for {path}')

    reader = imageio_ffmpeg.read_frames(str(path))
    try:
        metadata = next(reader)
        decoded = sum(1 for _ in reader)
    finally:
        reader.close()
    if decoded != count or tuple(metadata['size']) != tuple(size):
        raise RuntimeError(f'Video verification failed for {path}: {metadata}, {decoded} frames')
    return dict(frames=count, fps=fps, size=size)


def fit_feature_colors(x):
    mean = x.mean(0)
    centered = x - mean
    _, basis = np.linalg.eigh(centered.T @ centered)
    basis = basis[:, -3:][:, ::-1]
    for index in range(3):
        if basis[np.argmax(abs(basis[:, index])), index] < 0:
            basis[:, index] *= -1
    low, high = np.percentile(centered @ basis, [1, 99], axis=0)
    return dict(mean=mean, basis=basis, low=low, high=high)


def feature_rgb(features, mean, basis, low, high):
    projected = ((features - mean) @ basis - low) / np.maximum(high - low, 1e-8)
    return np.uint8(np.clip(projected, 0, 1) * 255)


def export(run_dir, fps=6):
    root = Path(run_dir)
    data = load_arrays(root / 'collection.npz', ['rgb', 'features', 'positions_eval'])
    config = json.loads((root / 'episode.json').read_text())
    if len(data['rgb']) != len(config['actions']) + 1:
        raise ValueError('Collection must contain one initial image plus one image per action')

    x = data['features'].reshape(-1, data['features'].shape[-1])[::3]
    colors = fit_feature_colors(x)
    np.savez(root / 'pca.npz', **colors)

    def color(features):
        return feature_rgb(features, **colors)

    def video_frame(rgb, features, title, caption):
        image = Image.new('RGB', (960, 592), '#f5f7fa')
        draw = ImageDraw.Draw(image)
        for y, text, size in [
            (12, title, 23), (49, 'RGB observation', 18), (530, caption, 18),
            (560, 'Matterport3D scan | Bedroom to TV room | DINOv2-S/14', 16),
        ]:
            draw.text((24, y), text, font=font(size), fill='#17212d')
        draw.text((504, 49), 'DINO features | shared PCA', font=font(18), fill='#17212d')
        image.paste(Image.fromarray(rgb).resize((432, 432)), (24, 82))
        image.paste(Image.fromarray(color(features)).resize(
            (432, 432), Image.Resampling.NEAREST), (504, 82))
        return image

    def panel(items, path, title):
        figure, axes = plt.subplots(2, len(items), figsize=(4 * len(items), 8), squeeze=False)
        for index, (name, rgb, features) in enumerate(items):
            axes[0, index].imshow(rgb)
            axes[0, index].set_title(name, weight='bold')
            axes[1, index].imshow(color(features), interpolation='nearest')
            axes[1, index].set_title('DINO features')
        for axis in axes.flat:
            axis.axis('off')
        figure.suptitle(title, fontsize=16, weight='bold')
        figure.tight_layout(rect=[0, 0, 1, .95])
        figure.savefig(path, dpi=140, bbox_inches='tight')
        plt.close(figure)

    verified = {}
    verified['collection'] = write_video(
        root / 'collection_rgb_dino.mp4',
        (video_frame(rgb, features, f'Collection | observation {index}',
                     'Initial' if index == 0 else config['actions'][index - 1])
         for index, (rgb, features) in enumerate(zip(data['rgb'], data['features']))),
        (960, 592), fps,
    )
    saved = {}
    for variant, label in [('graph_mpc', 'Graph + MPC'), ('local_mpc', 'Local MPC only')]:
        folder = root / variant
        states = load_arrays(folder / 'states.npz')
        saved[variant] = states
        report = json.loads((folder / 'report.json').read_text())
        count = len(states['execution_rgb'])
        if count != len(states['execution_dino']) or count != len(report['execution_phases']):
            raise ValueError(f'Execution arrays and phase labels differ in length: {variant}')

        def execution_frames(composite=False):
            top = Image.new('RGB', (960, 1088), '#f5f7fa')
            draw = ImageDraw.Draw(top)
            for x, key, title in [
                (24, 'initial_rgb', 'Initial state | bedroom'),
                (504, 'goal_rgb', 'Goal state | TV room'),
            ]:
                draw.text((x, 15), title, font=font(23), fill='#17212d')
                top.paste(Image.fromarray(states[key]).resize((432, 432)), (x, 52))
            for frame_index in range(count + round(2 * fps)):
                index = min(frame_index, count - 1)
                image = video_frame(
                    states['execution_rgb'][index], states['execution_dino'][index],
                    f'{label} | frame {index}', report['execution_phases'][index],
                )
                if composite:
                    top.paste(image, (0, 496))
                    image = top.copy()
                    if frame_index == count // 2:
                        image.save(folder / 'composite_preview.png')
                yield image

        verified[variant] = write_video(
            folder / 'execution_rgb_dino.mp4', execution_frames(), (960, 592), fps,
        )
        verified[variant + '_composite'] = write_video(
            folder / 'initial_goal_execution.mp4', execution_frames(True), (960, 1088), fps,
        )
        panel([
            ('Final', states['final_rgb'], states['final_dino']),
            ('Goal', states['goal_rgb'], states['goal_dino']),
        ], folder / 'final_goal.png',
            f"{label} | final position error {report['final_position_error_m']:.2f} m")

    states = saved['graph_mpc']
    baseline = saved['local_mpc']
    panel([
        ('Initial', states['initial_rgb'], states['initial_dino']),
        ('Goal', states['goal_rgb'], states['goal_dino']),
    ], root / 'current_goal.png', 'Long-route initial and goal views')
    panel([
        ('Graph + MPC final', states['final_rgb'], states['final_dino']),
        ('Local-only final', baseline['final_rgb'], baseline['final_dino']),
        ('Goal', states['goal_rgb'], states['goal_dino']),
    ], root / 'final_comparison.png', 'Long-route results | shared DINO PCA colors')

    figure, axis = plt.subplots(figsize=(12, 5))
    positions = data['positions_eval']
    axis.plot(positions[:, 0], positions[:, 2], ':', color='gray', label='Collection')
    for key, label in [('graph_mpc', 'Graph + MPC'), ('local_mpc', 'Local only')]:
        positions = saved[key]['positions_eval']
        axis.plot(positions[:, 0], positions[:, 2], '.-', label=label, alpha=.7)
    start = data['positions_eval'][0]
    axis.scatter(start[0], start[2], marker='s', s=90, c='black', label='Start')
    axis.scatter(config['goal'][0], -config['goal'][1], marker='*', s=180, c='green', label='Goal')
    axis.axis('equal')
    axis.legend()
    axis.grid(alpha=.2)
    axis.set_title('Executed paths | ground truth for evaluation only')
    axis.set_xlabel('World x (m)')
    axis.set_ylabel('World z (m)')
    figure.tight_layout()
    figure.savefig(root / 'trajectories.png', dpi=140)
    plt.close(figure)
    (root / 'media_verification.json').write_text(json.dumps(verified, indent=2))
    print(json.dumps(verified, indent=2))
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path('outputs/long_route'))
    parser.add_argument('--fps', type=float, default=6, help='Playback rate; not physical robot time')
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error('--fps must be a positive finite number')
    export(args.run_dir, args.fps)


if __name__ == '__main__':
    main()
