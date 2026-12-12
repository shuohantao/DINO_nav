"""Export benchmark reports and all-scenes chart data to results.mat."""
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
from scipy.io import savemat

from benchmark import MANIFEST, ROOT, Perturbation
from collect_trajectories import available_scans, open_scan
from navigation import HabitatRoom
from visualize_results import METRICS, METHODS, add_legacy_poses, load_conditions

GRAPH_METRICS = (
    ('success', 'Success rate (%)'),
    *((field, f'Median {label if field == "final_goal_dino_cosine_distance" else label.lower()}')
      for field, label in METRICS),
    ('local_plan_ms', 'Median planning time per action (ms)'),
)
GRAPH_COLORS = ('#65daca', '#91b6ff', '#ffbf73', '#db9df1', '#b4d77a',
                '#ff9189', '#8dd8ff', '#efd475', '#c5a0ff', '#f3a7c6')


def graph_data(conditions, names):
    present = {method for _, trials in conditions.values()
               for row in trials.values() for method in row['methods']}
    methods = [method for method in METHODS if method in present]
    methods.extend(sorted(present.difference(METHODS)))
    shape = (len(names), len(methods))
    values = np.full((len(GRAPH_METRICS), *shape), np.nan)
    actions, distance = np.empty(shape, dtype=object), np.empty(shape, dtype=object)
    for i, name in enumerate(names):
        rows = sorted(conditions[name][1].items())
        for j, method in enumerate(methods):
            results = [row['methods'][method] for _, row in rows if method in row['methods']]
            for k, (field, _) in enumerate(GRAPH_METRICS):
                if field == 'local_plan_ms':
                    samples = [sample for result in results for sample in (result.get(field) or [])
                               if sample is not None]
                else:
                    samples = [result[field] for result in results if result.get(field) is not None]
                if samples:
                    values[k, i, j] = (100 * sum(samples) / len(samples) if field == 'success'
                                       else median(samples))
            pairs = [(r['actions'], r['travel_m']) for r in results
                     if r.get('actions') is not None and r.get('travel_m') is not None]
            actions[i, j] = np.cumsum([0, *(count for count, _ in pairs)]) if pairs else np.array([])
            distance[i, j] = np.cumsum([0, *(travel for _, travel in pairs)]) if pairs else np.array([])
    return methods, values, actions, distance


def replay_errors(episode, names, methods, conditions, env):
    env.reset(episode['goal'])
    goal_position, goal_heading = np.array(env.position()), env.heading()
    shape = (len(names), len(methods))
    position_errors = np.empty(shape, dtype=object)
    heading_errors = np.empty(shape, dtype=object)
    # Pose measurements need no rendered sensor frames during command replay.
    motion = SimpleNamespace(agent=env.agent, sim=env.sim, heading=env.heading, quat=env.quat,
                             step=env.agent.act, observe=lambda: None)
    episode_id = episode['episode']
    for i, name in enumerate(names):
        settings, trials = conditions[name]
        noise = Perturbation(**settings) if settings is not None else None
        results = trials.get(episode_id, {}).get('methods', {})
        for j, method in enumerate(methods):
            position_errors[i, j] = heading_errors[i, j] = np.array([])
            if method not in results:
                continue
            result = results[method]
            env.reset(episode['start'])
            if noise is not None:
                seed = np.random.SeedSequence([noise.seed, *episode_id.encode('utf-8')])
                rng = np.random.default_rng(seed.spawn(3)[2])
            positions = [env.position()]
            headings = [env.heading()]
            for action in result['action_trace']:
                if action != 'stop':
                    if noise is None:
                        motion.step(action)
                    else:
                        noise.step(motion, action, rng)
                positions.append(env.position())
                headings.append(env.heading())
            position = np.linalg.norm(np.asarray(positions) - goal_position, axis=1)
            heading = np.abs(np.rad2deg((np.asarray(headings) - goal_heading + np.pi) % (2 * np.pi) - np.pi))
            if (abs(position[-1] - result['final_position_m']) > .001
                    or abs(heading[-1] - result['final_heading_deg']) > .01):
                raise ValueError(f'Replay pose mismatch for {episode_id}, {name}, {method}')
            position_errors[i, j], heading_errors[i, j] = position, heading
    return dict(error_episode_id=episode_id, position_error_trace_m=position_errors,
                heading_error_trace_deg=heading_errors)


def export_results(directory, episode_number=None, data_dir=ROOT / 'data/mp3d_example'):
    episodes, conditions = load_conditions(directory)
    names = sorted(conditions, key=lambda name: (name != 'nominal', name))
    methods, values, actions, distance = graph_data(conditions, names)
    sources = sorted([*directory.glob('*.json'), *directory.glob('*/*.json')])
    colors = [GRAPH_COLORS[i % len(GRAPH_COLORS)] for i in range(len(methods))]
    output = directory / 'results.mat'
    data = dict(
        configurations=np.array(names, dtype=object),
        method_ids=np.array(methods, dtype=object),
        method_labels=np.array([METHODS.get(method, method) for method in methods], dtype=object),
        method_colors=np.array([[int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)] for color in colors]),
        metric_keys=np.array([field for field, _ in GRAPH_METRICS], dtype=object),
        metric_labels=np.array([label for _, label in GRAPH_METRICS], dtype=object),
        metric_values=values,
        cumulative_actions=actions,
        cumulative_distance_m=distance,
        source_files=np.array([path.relative_to(directory).as_posix() for path in sources], dtype=object),
        source_json=np.array([path.read_text(encoding='utf-8') for path in sources], dtype=object),
    )
    if episode_number is not None:
        if not 1 <= episode_number <= len(episodes):
            raise ValueError(f'Episode index must be between 1 and {len(episodes)}')
        add_legacy_poses(episodes, directory)
        episode = episodes[sorted(episodes)[episode_number - 1]]
        scan = episode.get('scan')
        config = data_dir / 'mp3d.scene_dataset_config.json'
        if scan is None:
            manifest = json.loads(MANIFEST.read_text())
            scan = manifest['scene']
            env = HabitatRoom(data_dir / scan / f'{scan}.glb', manifest['floor_height'], config)
        else:
            scenes = SimpleNamespace(data_dir=data_dir, meshes=available_scans(data_dir),
                                     dataset_config=config if config.is_file() else None)
            if scan not in scenes.meshes:
                raise ValueError(f'Scan {scan} not found under {data_dir}')
            env = open_scan(scenes, scan)
        try:
            data.update(replay_errors(episode, names, methods, conditions, env))
        finally:
            env.close()
    with NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        savemat(temporary, data, appendmat=False, do_compression=True)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True, help='Directory containing benchmark JSON reports')
    parser.add_argument('--episode-errors', type=int, metavar='N',
                        help='Replay the Nth episode (sorted by ID) to export per-action position and heading errors')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/mp3d_example',
                        help='Scene asset directory for episode replay')
    args = parser.parse_args()
    print(export_results(args.run_dir, args.episode_errors, args.data_dir))


if __name__ == '__main__':
    main()
