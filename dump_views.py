"""Save what the survey and the robot saw in benchmark episodes, to study the measurement on real images offline.

  bash run_wsl.sh dump_views.py --split val --output outputs/views

One <episode>.npz per episode. No RGB is saved: DINO features, depth samples and poses only.
  survey_*  one entry per survey node: the views the graph is built from
  run_*     one entry per step of graph_replay from the episode's start: a robot that starts off the survey
  spin_*    24 views from the episode's start, turning right 15 degrees at a time: everything it could see by turning
  goal_*    the goal image
Poses are true poses [x, -z, heading in radians], as in the manifest. They are for scoring only.
Patch features are stored as int8 to keep the files small: feature = int8 value * patch_scale. The change in a
cosine similarity is below 0.005.
Depth is stored as the 64 x 64 samples navigation.LocalMap takes, so LocalMap(depth, patches) is unchanged.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import ACTIONS, MANIFEST, ROOT, survey
from navigation import Dino, Graph, HabitatRoom

def depth_samples(depth):
    """The 64 x 64 depth samples that navigation.LocalMap reads from a depth image."""
    h, w = depth.shape
    v, u = np.mgrid[0:64, 0:64]
    px, py = (u + .5) * w / 64, (v + .5) * h / 64
    return depth[np.minimum(py.astype(int), h - 1), np.minimum(px.astype(int), w - 1)].astype(np.float32)


class Views:
    """A list of views: patch features, descriptor, depth samples and the true pose of each."""

    def __init__(self, env, encoder):
        self.env, self.encoder = env, encoder
        self.patches, self.descriptors, self.depth, self.poses = [], [], [], []

    def add(self, rgb, depth):
        patches, descriptor = self.encoder(rgb)
        x, _, z = self.env.position()
        self.patches.append(np.asarray(patches, dtype=np.float32))
        self.descriptors.append(np.asarray(descriptor, dtype=np.float32))
        self.depth.append(depth_samples(depth))
        self.poses.append([x, -z, self.env.heading()])
        return patches, descriptor

    def arrays(self, name):
        return {f'{name}_patches': np.array(self.patches), f'{name}_descriptors': np.array(self.descriptors),
                f'{name}_depth': np.array(self.depth), f'{name}_poses': np.array(self.poses)}


def dump(env, episode, encoder):
    graph = Graph()                                        # built as benchmark.prepare_episode builds it
    nodes = Views(env, encoder)
    for key, rgb, depth in survey(env, episode):
        patches, descriptor = nodes.add(rgb, depth)
        graph.add(patches, descriptor, [ACTIONS[key]] if key is not None else None)

    goal = Views(env, encoder)
    _, goal_descriptor = goal.add(*env.reset(episode['goal']))

    run = Views(env, encoder)                              # graph_replay from the episode's start
    _, descriptor = run.add(*env.reset(episode['start']))
    start_node, goal_node = graph.nearest(descriptor), graph.nearest(goal_descriptor)
    try:
        route = [action for _, edge in graph.route(start_node, goal_node) for action in edge]
    except ValueError:
        route = []                                         # retrieval put the goal before the start
    for action in route:
        run.add(*env.step(action))

    spin = Views(env, encoder)                             # a full turn on the spot at the start
    spin.add(*env.reset(episode['start']))
    for _ in range(23):
        spin.add(*env.step('right'))

    saved = dict(episode=episode['id'], tape=''.join(episode['survey']), survey_start=np.array(episode['survey_start']),
                 start=np.array(episode['start']), goal=np.array(episode['goal']), start_node=start_node,
                 goal_node=goal_node, run_actions=''.join(action[0].upper() for action in route),
                 **nodes.arrays('survey'), **run.arrays('run'), **spin.arrays('spin'), **goal.arrays('goal'))
    # One scale for the whole episode: the largest component becomes 127.
    names = [name for name in saved if name.endswith('_patches')]
    saved['patch_scale'] = max(float(np.abs(saved[name]).max()) for name in names) / 127
    for name in names:
        saved[name] = np.rint(saved[name] / saved['patch_scale']).astype(np.int8)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument('--split', choices=('val', 'test', 'all'))
    select.add_argument('--episode', nargs='+', help='One or more episode IDs, e.g. val-short-01')
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/mp3d_example')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/views')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    episodes = [row for row in manifest['episodes']
                if args.split in (row['split'], 'all') or row['id'] in (args.episode or ())]
    if not episodes:
        parser.error('Unknown episode ID')
    args.output.mkdir(parents=True, exist_ok=True)
    scene = manifest['scene']
    encoder = Dino()
    env = HabitatRoom(args.data_dir / scene / f'{scene}.glb', manifest['floor_height'],
                      args.data_dir / 'mp3d.scene_dataset_config.json')
    try:
        for episode in episodes:
            saved = dump(env, episode, encoder)
            path = args.output / f"{episode['id']}.npz"
            np.savez_compressed(path, **saved)
            print(f"{path}: {len(saved['survey_poses'])} survey views, {len(saved['run_poses'])} replay views, "
                  f"start node {saved['start_node']}, goal node {saved['goal_node']}, "
                  f"{path.stat().st_size / 1e6:.1f} MB", flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
