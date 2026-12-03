"""Build an HTML benchmark report and replay saved controller actions as MP4s."""
import argparse
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import os
from pathlib import Path
from shutil import copyfileobj, which
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from urllib.parse import parse_qs, quote, urlencode, urlsplit

import numpy as np
from matplotlib.figure import Figure
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from benchmark import MANIFEST, ROOT, Perturbation, TrialObservations
from collect_trajectories import available_scans, open_scan
from navigation import Dino, HabitatRoom
from visualize import feature_rgb, fit_feature_colors, write_video
from visualize_benchmark import (
    ACCENT, DEPTH_LUT, MUTED, FloorPlan, caption, validation_colors,
)


METHODS = {
    'graph_mpc': 'Graph + feature MPC',
    'local_mpc': 'Local feature MPC',
    'graph_replay': 'Graph replay',
    'graph_rgb_mpc': 'Graph + RGB-splat MPC',
    'graph_closed_mpc': 'Closed-loop graph + MPC',
    'graph_align_mpc': 'Aligned graph replay + MPC',
    'graph_mpc_pose': 'Graph + pose-space MPC',
    'closed_loop': 'Graph + pose-estimate following',
    'map_planner': 'SLAM map + grid planner',
    'map_planner_oracle': 'SLAM map + grid planner (true poses)',
}
SIZE = (1120, 704)
FPS = 6
METRICS = (
    ('final_position_m', 'Position error (m)'),
    ('final_heading_deg', 'Heading error (°)'),
    ('final_goal_dino_cosine_distance', 'DINO cosine distance'),
    ('travel_m', 'Travel (m)'),
    ('actions', 'Actions'),
)


def load_conditions(directory):
    episodes = {}
    perturbed = {}
    sources = sorted([*directory.glob('*.json'), *directory.glob('*/*.json')])
    for index, path in enumerate(sources, 1):
        print(f'[JSON {index}/{len(sources)}] Reading {path.name}', flush=True)
        record = json.loads(path.read_text())
        if 'combination' in record:
            saved = {'rgb_model': 'color_offset', **record['settings']}
            settings, trials = perturbed.setdefault(record['combination'], (saved, {}))
            if settings != saved:
                raise ValueError(f'Conflicting settings for {record["combination"]} in {path}')
            trials.update((row['episode'], row) for row in record['episodes'])
        elif 'episode' in record and 'methods' in record:
            episodes[record['episode']] = record
        print(f'[JSON {index}/{len(sources)}] Read {path.name} · '
              f'{len(sources) - index} files left', flush=True)
    if not episodes:
        raise ValueError(f'No nominal episode reports in {directory}')
    conditions = {'nominal': (None, episodes)}
    conditions.update(perturbed)
    # Older single-condition runs stored the perturbed results inline.
    if 'custom' not in conditions:
        for episode, row in episodes.items():
            if 'perturbation' in row:
                noise = row['perturbation']
                settings = {'rgb_model': 'color_offset', **noise.get('settings', noise.get('sensor_noise'))}
                _, trials = conditions.setdefault('custom', (settings, {}))
                trials[episode] = {**row, 'methods': noise['methods']}
    return episodes, conditions


def image_panel(frame, image, xy, size, nearest=False):
    mode = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    frame.paste(Image.fromarray(image).resize((size, size), mode), xy)


class NavmeshPlan(FloorPlan):
    """Draw a top-down outline of the navigable surface."""

    def __init__(self, pathfinder):
        vertices = np.array([list(v) for v in pathfinder.build_navmesh_vertices()])
        triangles = np.asarray(pathfinder.build_navmesh_vertex_indices()).reshape(-1, 3)
        points = vertices[:, [0, 2]] * [1, -1]
        low, high = points.min(0), points.max(0)
        self.center = (low + high) / 2
        self.scale = min(np.array([250, 118]) / np.maximum(high - low, 1e-6))
        pixels = [self.pixel(point) for point in points]
        mask = Image.new('1', (264, 132))
        draw = ImageDraw.Draw(mask)
        for triangle in triangles:
            draw.polygon([pixels[i] for i in triangle], fill=1)
        walkable = np.asarray(mask)
        palette = np.array([[21, 30, 39], [41, 54, 67], [84, 101, 116]], dtype=np.uint8)
        classes = walkable.astype(np.uint8)
        classes[walkable & ~binary_erosion(walkable)] = 2
        self.base = Image.fromarray(palette[classes])


def trial_frames(env, episode, method, result, condition, noise, encoder, colors, floor):
    goal_rgb, _ = env.reset(episode['goal'])
    goal_position = np.array(env.position())
    goal_heading = env.heading()
    goal_pixel = floor.pixel(goal_position[[0, 2]] * [1, -1])
    goal_patches, _ = encoder(goal_rgb)
    base = Image.new('RGB', SIZE, '#10171e')
    draw = ImageDraw.Draw(base)
    caption(draw, (20, 12), f"{episode['episode']}   /   {METHODS[method]}   /   {condition}", 24)
    caption(draw, (20, 46), 'Current RGB', 18)
    caption(draw, (388, 46), 'Current depth · 0–6 m', 18)
    caption(draw, (756, 46), 'Current DINO patches', 18)
    caption(draw, (20, 425), 'Goal RGB', 18)
    caption(draw, (250, 425), 'Goal DINO patches', 18)
    boundary = 'navmesh boundary' if isinstance(floor, NavmeshPlan) else 'room boundaries'
    caption(draw, (480, 425), f'Robot path · {boundary}', 18)
    for x, label, color in [(942, 'Start', '#ffffff'), (942, 'Goal', '#ffbe74'),
                            (942, 'Current', ACCENT)]:
        y = {'Start': 475, 'Goal': 510, 'Current': 545}[label]
        draw.ellipse((x, y+5, x+9, y+14), fill=color)
        caption(draw, (x+18, y), label, 16, MUTED)
    image_panel(base, goal_rgb, (20, 452), 208)
    image_panel(base, feature_rgb(goal_patches, **colors), (250, 452), 208, True)

    actions = result['action_trace']
    observations = TrialObservations(env, episode['episode'], episode['start'], noise)
    rgb, depth = observations.rgb, observations.depth
    trail = []
    for step, action in enumerate(['initial', *actions]):
        if action not in ('initial', 'stop'):
            rgb, depth = observations.step(action)
        patches, _ = encoder(rgb)
        valid = np.isfinite(depth) & (depth > 0)
        bins = (np.clip(np.where(valid, depth, 0) / 6, 0, 1) * 255).astype(np.uint8)
        depth_image = DEPTH_LUT[bins]
        depth_image[~valid] = 0

        position = np.array(env.position())
        trail.append(floor.pixel(position[[0, 2]] * [1, -1]))
        frame = base.copy()
        for x, view in zip((20, 388, 756), (rgb, depth_image, feature_rgb(patches, **colors))):
            image_panel(frame, view, (x, 73), 344, x != 20)
        frame.paste(floor.render(trail, trail[0], goal_pixel).resize(
            (448, 224), Image.Resampling.NEAREST), (480, 452))
        status = f'{step}/{len(actions)}   {action.replace("_", " ").title()}'
        if step == len(actions):
            status += f"   ·   {result['termination'].replace('_', ' ')}"
        caption(ImageDraw.Draw(frame), (20, 675), status, 16, MUTED)
        yield frame
        if step == len(actions):
            position_error = np.linalg.norm(position - goal_position)
            heading_error = abs(math.degrees(math.remainder(env.heading() - goal_heading, 2 * math.pi)))
            if (abs(position_error - result['final_position_m']) > 0.001
                    or abs(heading_error - result['final_heading_deg']) > 0.01):
                raise ValueError('Replayed final pose differs from the saved errors')
            for _ in range(FPS // 2):
                yield frame


def number(value):
    return '—' if value is None else f'{value:.3f}'.rstrip('0').rstrip('.')


def table(headings, rows):
    def cells(tag, row):
        return '<tr>' + ''.join(f'<{tag}>{cell}</{tag}>' for cell in row) + '</tr>'

    return ('<table><thead>' + cells('th', headings) + '</thead><tbody>'
            + ''.join(cells('td', row) for row in rows) + '</tbody></table>')


def perturbation_table(settings):
    settings = settings or {'noise': 'Disabled'}
    headings = [escape(key.replace('_', ' ').capitalize()) for key in settings]
    values = [escape(str(value)) for value in settings.values()]
    return '<div class="settings">' + table(headings, [values]) + '</div>'


def matlab_chart(title, label, configs, methods, colors, values, filename, percent):
    def literal(value):
        return "'" + value.replace("'", "''") + "'"

    def labels(items):
        return '{' + ', '.join(literal(item) for item in items) + '}'

    matrix = '; '.join(' '.join('NaN' if np.isnan(value) else repr(float(value)) for value in row)
                       for row in values)
    palette = '; '.join(' '.join(f'{int(color[i:i+2], 16) / 255:.6f}' for i in (1, 3, 5))
                        for color in colors)
    return '\n'.join([
        "% Run this script in MATLAB to save an editable figure in the current folder.",
        "f = figure('Visible', 'off', 'Color', 'white');",
        "ax = axes('Parent', f);",
        f"values = [{matrix}];",
        f"colors = [{palette}];",
        # MATLAB treats a single-row matrix as a vector. Add a hidden second group.
        "n = size(values, 1);",
        "if n == 1 && size(values, 2) > 1",
        "    values(2, :) = NaN;",
        "end",
        "bars = bar(ax, 1:size(values, 1), values, 'grouped');",
        "for k = 1:numel(bars)",
        "    bars(k).FaceColor = colors(k, :);",
        "end",
        "xlim(ax, [0.5 n+0.5]);",
        f"set(ax, 'XTick', 1:n, 'XTickLabel', {labels(configs)}, 'TickLabelInterpreter', 'none');",
        f"title(ax, {literal(title)}, 'Interpreter', 'none');",
        f"ylabel(ax, {literal(label)}, 'Interpreter', 'none');",
        "xlabel(ax, 'Configuration');",
        f"legend(ax, bars, {labels(methods)}, 'Location', 'northoutside', 'Interpreter', 'none');",
        "grid(ax, 'on');",
        "ylim(ax, [0 105]);" if percent else "limits = ylim(ax); ylim(ax, [0 max(limits(2), eps)]);",
        f"savefig(f, {literal(filename)});",
        "close(f);",
        "",
    ])


def matlab_figures(scripts, executable):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        commands = []
        for stem, script in scripts.items():
            (root / f'{stem}.m').write_text(script, encoding='utf-8')
            commands.append(f"run('{stem}.m')")
        subprocess.run([executable, '-batch', '; '.join(commands)], cwd=root, check=True)
        return {stem: (root / f'{stem}.fig').read_bytes() for stem in scripts}


def report_graphs(conditions, names, matlab=None):
    """Pool episodes across scenes for each controller and condition."""
    metrics = (('success', 'Success rate (%)'), *(
        (field, f'Median {label.lower()}') for field, label in METRICS))
    methods = [method for method in METHODS if any(
        method in row['methods'] for _, trials in conditions.values() for row in trials.values())]
    if not methods:
        return '<details><summary>Graphs</summary><p>No controller results available.</p></details>'

    grouped = {
        method: [[row['methods'][method] for row in conditions[name][1].values()
                  if method in row['methods']] for name in names]
        for method in methods
    }
    palette = ('#65daca', '#91b6ff', '#ffbf73', '#db9df1',
               '#b4d77a', '#ff9189', '#8dd8ff', '#efd475')
    centers = np.arange(len(names))
    width = .82 / len(methods)
    parts = ['<details class="graphs"><summary>Graphs</summary>']
    if not matlab:
        parts.append('<p>Use <code>--matlab</code> to enable direct FIG downloads. '
                     'The MATLAB scripts below can also generate the figures.</p>')
    scripts, images = {}, {}
    for field, label in metrics:
        title = f'{label} · all scenes'
        series = []
        fig = Figure(figsize=(max(9, 1.5 * len(names)), 5), facecolor='#1a252e',
                     layout='constrained')
        ax = fig.subplots()
        ax.set_facecolor('#1a252e')
        for index, method in enumerate(methods):
            color = palette[index % len(palette)]
            values = []
            for results in grouped[method]:
                samples = [r[field] for r in results if r.get(field) is not None]
                if not samples:
                    values.append(np.nan)
                elif field == 'success':
                    values.append(100 * sum(samples) / len(samples))
                else:
                    values.append(median(samples))
            x = centers + (index - (len(methods) - 1) / 2) * width
            ax.bar(x, values, width=width * .88, color=color, alpha=.66, label=METHODS[method])
            series.append(values)
        ax.set_title(title, color='#edf3f4', fontweight='bold', pad=12)
        ax.set_ylabel(label, color='#aab9c5')
        ax.set_xlabel('Configuration', color='#aab9c5')
        ax.set_xticks(centers, [name.replace('_', '\n') for name in names])
        ax.tick_params(colors='#aab9c5', length=0)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#354652')
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_ylim(bottom=0, top=105 if field == 'success' else None)
        if field == 'success':
            ax.set_yticks(range(0, 101, 20))
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.12), ncol=min(3, len(methods)),
                  fontsize=8, frameon=False, labelcolor='#edf3f4')
        with BytesIO() as image:
            fig.savefig(image, format='png', dpi=130)
            images[field] = (title, b64encode(image.getvalue()).decode('ascii'))
        scripts[field] = matlab_chart(
            title, label, [name.replace('_', ' ') for name in names],
            [METHODS[method] for method in methods],
            [palette[i % len(palette)] for i in range(len(methods))],
            np.array(series).T, f'{field}.fig', field == 'success')
    figures = matlab_figures(scripts, matlab) if matlab else {}
    for field, (title, encoded) in images.items():
        parts.append(f'<img loading="lazy" alt="{escape(title)}" src="data:image/png;base64,{encoded}">')
        if field in figures:
            data = b64encode(figures[field]).decode('ascii')
            parts.append(f'<a class="graph-download" download="{field}.fig" '
                         f'href="data:application/octet-stream;base64,{data}">Save MATLAB .fig</a>')
        else:
            data = b64encode(scripts[field].encode('utf-8')).decode('ascii')
            parts.append('<button disabled>Save MATLAB .fig</button> '
                         f'<a class="graph-download" download="{field}.m" '
                         f'href="data:application/octet-stream;base64,{data}">Download MATLAB script</a>')
    parts.append('</details>')
    return ''.join(parts)


def render_report(output, episodes, conditions, clips, failures, server_url=None, matlab=None):
    parts = ["""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DINO-Nav benchmark report</title>
<style>
body{margin:2rem auto;padding:0 1rem;max-width:1250px;background:#111920;color:#edf3f4;font:16px system-ui}
a{color:#7fe2d2} h2{margin-top:2.5rem} table{border-collapse:collapse;width:100%;margin:.8rem 0}
th,td{text-align:left;padding:.45rem;border-bottom:1px solid #354652} th{color:#aab9c5}
details{margin:.5rem 0;padding:.6rem;background:#1a252e} summary{cursor:pointer}
.graphs img{display:block;width:100%;height:auto;margin:.75rem 0}
.graph-download{display:inline-block;padding:.4rem .7rem;border:1px solid #47626d;border-radius:.25rem}
video{width:100%;max-width:740px} code{overflow-wrap:anywhere} section{overflow-x:auto}
button{margin:.25rem 0;padding:.4rem .7rem;cursor:pointer}
.settings{overflow-x:auto}
.settings table{width:auto;font-size:.85rem;white-space:nowrap}
.settings td,.settings th{padding:.22rem .65rem}
.local-file .render-form{display:none}
.local-file .server-notice{display:block}
</style>
<h1>DINO-Nav benchmark report</h1>
<p>Errors come from the saved trial results. Videos replay the action traces at 6 actions per second.
The goal is a fixed reference image. DINO patch colors share a PCA basis within each scene.</p>
<p><strong>Termination</strong> · <code>stop</code> means the controller chose to stop,
<code>no_route</code> means no directed graph path was found, and <code>budget</code> means
the trial used its action allowance without a stop. Success requires a stop within 0.30 m and 15° of the goal.</p>
"""]
    if server_url:
        url = escape(server_url, quote=True)
        parts.append('<script>if (location.protocol === "file:") '
                     'document.documentElement.classList.add("local-file");</script>'
                     '<p class="server-notice" hidden>To render or delete videos, keep the '
                     f'visualizer running and <a href="{url}">open the served report</a>.</p>')
    names = sorted(conditions, key=lambda name: (name != 'nominal', name))
    parts.append(report_graphs(conditions, names, matlab))
    parts.append('<nav>' + ' · '.join(
        f'<a href="#{escape(name, quote=True)}">{escape(name.replace("_", " ").title())}</a>'
        for name in names) + '</nav>')

    for condition in names:
        settings, trials = conditions[condition]
        label = condition.replace('_', ' ').title()
        parts.append(f'<section id="{escape(condition, quote=True)}"><h2>{escape(label)}</h2>')
        parts.append(perturbation_table(settings))
        split_rows = []
        scans = sorted({episodes[eid]['scan'] for eid in trials if 'scan' in episodes[eid]})
        if scans:
            groups = [('All scans', list(trials))]
            groups.extend((scan, [eid for eid in trials if episodes[eid].get('scan') == scan])
                          for scan in scans)
        else:
            groups = [(f'{split} {group or "all"}',
                       [eid for eid in trials if episodes[eid]['split'] == split
                        and (group is None or episodes[eid]['group'] == group)])
                      for split, group in (('test', None), ('test', 'short'), ('test', 'long'), ('val', None))]
        for group_label, episode_ids in groups:
            for method, name in METHODS.items():
                results = [trials[eid]['methods'][method] for eid in episode_ids
                           if method in trials[eid]['methods']]
                if results:
                    values = [[r[key] for r in results if r.get(key) is not None] for key, _ in METRICS]
                    split_rows.append((escape(group_label), name,
                                       f'{sum(r["success"] for r in results)} / {len(results)}',
                                       *(number(median(v)) if v else '—' for v in values)))
        parts.append(table(('Group' if scans else 'Split', 'Method', 'Successes', *(f'Median {label.lower()}' for _, label in METRICS)),
                           split_rows))
        parts.append(f'<details><summary>Episode reports ({len(trials)})</summary>')
        for episode, row in sorted(trials.items()):
            parts.append(f'<details><summary>{escape(episode)}</summary>')
            parts.append(perturbation_table(settings))
            metrics = []
            media = []
            for method, result in row['methods'].items():
                name = METHODS[method]
                key = (condition, episode, method)
                metrics.append((name, 'Yes' if result['success'] else 'No', escape(result['termination']),
                                *(number(result.get(field)) for field, _ in METRICS)))
                if key in clips:
                    url = quote(clips[key].as_posix())
                    media.append(f'<details><summary>{name} video</summary>'
                                 f'<video controls preload="none" src="{url}"></video></details>')
                elif key in failures:
                    media.append(f'<p>{name} video unavailable: {escape(failures[key])}</p>')
                if server_url:
                    fields = ''.join(f'<input type="hidden" name="{field}" value="{escape(value, quote=True)}">'
                                     for field, value in zip(('condition', 'episode', 'method'), key))
                    media.append(f'<form class="render-form" method="post" action="/render" target="_blank">{fields}'
                                 f'<button>Open or render {name} video</button></form>')
            parts.append(table(('Method', 'Success', 'Termination', *(label for _, label in METRICS)), metrics))
            parts.extend(media)
            parts.append('</details>')
        parts.append('</details></section>')
    path = output / ('on_demand.html' if server_url else 'index.html')
    path.write_text('\n'.join(parts), encoding='utf-8')
    return path


def serve_report(output, episodes, conditions, args):
    """Queue one replay at a time and serve only report-owned video paths."""
    jobs = {}
    paths = {
        (condition, episode, method): output / 'videos' / condition / episode / f'{method}.mp4'
        for condition, (_, trials) in conditions.items()
        for episode, row in trials.items() for method in row['methods']
    }
    lock = Lock()

    def render_one(key):
        condition, episode, method = key
        command = [sys.executable, str(Path(__file__).resolve()), '--run-dir', str(args.run_dir.resolve()),
                   '--output', str(output.resolve()), '--manifest', str(args.manifest.resolve()),
                   '--data-dir', str(args.data_dir.resolve()), '--condition', condition,
                   '--episode', episode, '--method', method, '--video-only']
        if args.dataset_config:
            command.extend(['--dataset-config', str(args.dataset_config.resolve())])
        subprocess.run(command, check=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        class Handler(BaseHTTPRequestHandler):
            def reply(self, content, status=200, content_type='text/html; charset=utf-8'):
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self):
                request = urlsplit(self.path)
                if request.path == '/' and not request.query:
                    self.reply((output / 'on_demand.html').read_bytes())
                    return
                key = self.trial_key(parse_qs(request.query))
                path = paths.get(key)
                if path is None:
                    self.send_error(404)
                    return
                query = urlencode(dict(zip(('condition', 'episode', 'method'), key)))
                if request.path == '/video':
                    try:
                        stream = path.open('rb')
                    except FileNotFoundError:
                        self.send_error(404)
                        return
                    # Spool the file directly to the player without loading it into memory.
                    with stream:
                        self.send_response(200)
                        self.send_header('Content-Type', 'video/mp4')
                        self.send_header('Content-Length', str(os.fstat(stream.fileno()).st_size))
                        self.send_header('Cache-Control', 'no-store')
                        self.end_headers()
                        copyfileobj(stream, self.wfile)
                    return
                if request.path != '/watch':
                    self.send_error(404)
                    return
                with lock:
                    job = jobs.get(key)
                    if path.is_file():
                        fields = ''.join(
                            f'<input type="hidden" name="{field}" value="{escape(value, quote=True)}">'
                            for field, value in zip(('condition', 'episode', 'method'), key))
                        body = (f'<video controls autoplay style="max-width:100%" src="/video?{escape(query)}">'
                                f'</video><form method="post" action="/delete">{fields}'
                                '<button>Delete generated video</button></form>')
                    elif job and not job.done():
                        status = 'Rendering replay' if job.running() else 'Replay queued'
                        body = f'<meta http-equiv="refresh" content="3"><p>{status}…</p>'
                    else:
                        body = ('<p>Replay failed. See the terminal for details.</p>'
                                if job and job.exception() else '<p>No video is saved for this trial.</p>')
                page = (f'<!doctype html><meta charset="utf-8"><h1>{escape(" / ".join(key))}</h1>{body}'
                        '<p><a href="/">Back to report</a></p>')
                self.reply(page.encode())

            @staticmethod
            def trial_key(fields):
                return tuple(fields.get(field, [''])[0] for field in ('condition', 'episode', 'method'))

            def do_POST(self):
                # Reject cross-origin requests to this loopback-only service.
                origin = self.headers.get('Origin')
                if origin != f'http://127.0.0.1:{server.server_port}':
                    self.send_error(403)
                    return
                header = self.headers.get('Content-Length', '')
                length = int(header) if header.isascii() and header.isdecimal() and len(header) <= 4 else 0
                if not 0 < length <= 4096:
                    self.send_error(400)
                    return
                key = self.trial_key(parse_qs(self.rfile.read(length).decode()))
                if key not in paths or self.path not in ('/render', '/delete'):
                    self.send_error(404)
                    return
                with lock:
                    job = jobs.get(key)
                    if self.path == '/delete':
                        if job and not job.done():
                            self.send_error(409, 'Video is still rendering')
                            return
                        paths[key].unlink(missing_ok=True)
                        jobs.pop(key, None)
                    elif not paths[key].is_file() and (job is None or job.done()):
                        jobs[key] = pool.submit(render_one, key)
                self.send_response(303)
                query = urlencode(dict(zip(('condition', 'episode', 'method'), key)))
                self.send_header('Location', '/watch?' + query)
                self.end_headers()

        with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
            url = f'http://127.0.0.1:{server.server_port}'
            render_report(output, episodes, conditions, {}, {}, server_url=url, matlab=args.matlab)
            print(f'Open {url} · Ctrl+C to stop', flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


def export_scene_videos(output, episodes, conditions, encoder, env, setup, method_filter):
    clips, failures = {}, {}
    selected = {condition: (settings, sorted(trials.items()))
                for condition, (settings, trials) in conditions.items()}
    total = sum(1 for _, trials in selected.values() for _, row in trials
                for method in row['methods'] if not method_filter or method in method_filter)
    done = 0
    try:
        print(f'[Video setup] Fitting DINO display colors · {total} videos queued', flush=True)
        floor, colors = setup()
        for condition_index, (condition, (settings, trials)) in enumerate(selected.items(), 1):
            condition_label = f'[Condition {condition_index}/{len(selected)}] {condition}'
            noise = Perturbation(**settings) if settings is not None else None
            for episode_index, (episode, row) in enumerate(trials, 1):
                source = f'{episode}.json'
                if condition != 'nominal' and 'nominal_report' in row:
                    source = f'perturbation-{condition}.json (paired with {row["nominal_report"]})'
                episode_label = f'{condition_label} · episode {episode_index}/{len(trials)} {episode}'
                print(f'{episode_label} · {source}', flush=True)
                for method, result in row['methods'].items():
                    if method_filter and method not in method_filter:
                        continue
                    key = (condition, episode, method)
                    relative = Path('videos', condition, episode, f'{method}.mp4')
                    path = output / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pending = path.with_suffix('.pending.mp4')
                    print(f'[Video {done + 1}/{total}] Rendering {relative.as_posix()}', flush=True)
                    try:
                        frames = trial_frames(env, episodes[episode], method, result, condition,
                                              noise, encoder, colors, floor)
                        write_video(pending, frames, SIZE, FPS)
                        pending.replace(path)
                        clips[key] = relative
                        status = 'Saved'
                    except (RuntimeError, ValueError, OSError) as exc:
                        pending.unlink(missing_ok=True)
                        failures[key] = str(exc)
                        status = f'Failed ({exc})'
                    done += 1
                    print(f'[Video {done}/{total}] {status} · {relative.as_posix()} · '
                          f'{total - done} videos left', flush=True)
                print(f'{episode_label} complete · {len(trials) - episode_index} episodes left '
                      f'in this condition · {total - done} videos left overall', flush=True)
            print(f'{condition_label} complete · {len(selected) - condition_index} conditions left · '
                  f'{total - done} videos left', flush=True)
    finally:
        env.close()
    return clips, failures


def export_videos(output, episodes, conditions, args):
    selected = {}
    for condition, (settings, trials) in conditions.items():
        if args.condition and condition not in args.condition:
            continue
        for episode, row in trials.items():
            if args.episode and episode not in args.episode:
                continue
            if args.method and not any(method in row['methods'] for method in args.method):
                continue
            scope = selected.setdefault(episodes[episode].get('scan'), {})
            scope.setdefault(condition, (settings, {}))[1][episode] = row
    if not selected:
        return {}, {}
    config = args.dataset_config or args.data_dir / 'mp3d.scene_dataset_config.json'
    if args.dataset_config and not config.is_file():
        raise FileNotFoundError(config)
    scenes = SimpleNamespace(data_dir=args.data_dir, meshes=available_scans(args.data_dir),
                             dataset_config=config if config.is_file() else None)
    encoder = Dino()
    clips, failures = {}, {}
    for scan, scope in selected.items():
        if scan is None:
            manifest = json.loads(args.manifest.read_text())
            scene_id = manifest['scene']
            scene = args.data_dir / scene_id / f'{scene_id}.glb'
            env = HabitatRoom(scene, manifest['floor_height'], config)

            def setup():
                return FloorPlan(scene.with_suffix('.house')), validation_colors(env, manifest['episodes'], encoder)
        else:
            if scan not in scenes.meshes:
                raise ValueError(f'Scan {scan} not found under {args.data_dir}. Set --data-dir to the scene assets.')
            env = open_scan(scenes, scan)
            reference = min((row for row in episodes.values() if row.get('scan') == scan),
                            key=lambda row: row['episode'])

            def setup():
                samples = []
                for pose in (reference['start'], reference['goal']):
                    rgb, _ = env.reset(pose)
                    patches, _ = encoder(rgb)
                    samples.append(patches.reshape(-1, patches.shape[-1]))
                return NavmeshPlan(env.sim.pathfinder), fit_feature_colors(np.concatenate(samples))

        rendered, errors = export_scene_videos(output, episodes, scope, encoder, env, setup, args.method)
        clips.update(rendered)
        failures.update(errors)
    return clips, failures


def add_legacy_poses(episodes, run_dir):
    """Recover camera poses for older trajectory evaluations."""
    missing = {row['scan'] for row in episodes.values() if 'scan' in row and 'start' not in row}
    if not missing:
        return
    settings = run_dir / 'settings.json'
    if not settings.is_file():
        raise ValueError('Legacy trajectory reports need settings.json to locate the input tours')
    dataset = Path(json.loads(settings.read_text())['dataset'])
    for scan in missing:
        source = json.loads((dataset / f'{scan}.json').read_text())
        for episode in source['episodes']:
            if episode['id'] in episodes:
                episodes[episode['id']].setdefault('start', episode['start'])
                episodes[episode['id']].setdefault('goal', episode['goal'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Default: report/ under the run directory')
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/mp3d_example')
    parser.add_argument('--dataset-config', type=Path, help='Override the Habitat scene dataset config')
    parser.add_argument('--no-videos', action='store_true', help='Build tables without Habitat or DINO inference')
    parser.add_argument('--episode', action='append', help='Render videos only for this episode; repeat to add more')
    parser.add_argument('--condition', action='append', help='Render videos only for this condition; repeat to add more')
    parser.add_argument('--method', action='append', choices=METHODS, help='Render videos only for this method')
    parser.add_argument('--serve', action='store_true', help='Serve a report that renders videos on demand')
    parser.add_argument('--port', type=int, default=8765, help='Local report server port')
    parser.add_argument('--matlab', nargs='?', const='matlab', metavar='EXECUTABLE',
                        help='Add editable FIG downloads using MATLAB (default executable: matlab)')
    parser.add_argument('--video-only', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.matlab:
        executable = which(args.matlab)
        if executable is None:
            parser.error(f'MATLAB executable not found: {args.matlab}')
        args.matlab = str(Path(executable).resolve())

    episodes, conditions = load_conditions(args.run_dir)
    for values, available in ((args.episode, episodes), (args.condition, conditions)):
        unknown = set(values or ()) - available.keys()
        if unknown:
            parser.error(f'Unknown episode or condition: {", ".join(sorted(unknown))}')
    output = args.output or args.run_dir / 'report'
    output.mkdir(parents=True, exist_ok=True)
    clips, failures = {}, {}
    if args.serve:
        serve_report(output, episodes, conditions, args)
        return
    if not args.no_videos:
        add_legacy_poses(episodes, args.run_dir)
        clips, failures = export_videos(output, episodes, conditions, args)
    if args.video_only:
        if failures:
            raise SystemExit('Video replay failed')
        return
    for condition, (_, trials) in conditions.items():
        for episode, row in trials.items():
            for method in row['methods']:
                key = (condition, episode, method)
                relative = Path('videos', condition, episode, f'{method}.mp4')
                if key not in failures and (output / relative).is_file():
                    clips[key] = relative
    print(f'[Report] Writing {output / "index.html"}', flush=True)
    path = render_report(output, episodes, conditions, clips, failures, matlab=args.matlab)
    print(f'[Report] Saved {path} · {len(clips)} videos attached · {len(failures)} replay failures',
          flush=True)
    if failures:
        raise SystemExit(f'{len(failures)} video replays failed. See the report for details.')


if __name__ == '__main__':
    main()
