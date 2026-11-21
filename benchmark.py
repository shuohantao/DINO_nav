"""Run the four matched course-project methods on the frozen episode manifest."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from navigation import Dino, Graph, HabitatRoom, LocalMap, Planner, render_rgb_check

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'configs/course_benchmark.json'
METHODS = ('graph_mpc', 'local_mpc', 'graph_replay', 'graph_rgb_mpc')
ACTIONS = {'F': 'forward', 'L': 'left', 'R': 'right'}
ACTION_BUDGET = 250
HORIZON = 3
MIN_SURVEY_TRAVEL = {'short': 0.75, 'long': 3.0}
MIN_SURVEY_GAP = 0.12
MAX_SURVEY_GAP = 0.60


def survey(env, episode):
    """Replay the fixed mapping run independently of the evaluation poses."""
    rgb, depth = env.reset(episode['survey_start'])
    yield None, rgb, depth
    for key in episode['survey']:
        rgb, depth = env.step(ACTIONS[key])
        yield key, rgb, depth


def geodesic(env, start, goal):
    path = env.hs.ShortestPath()
    path.requested_start, path.requested_end = start, goal
    return float(path.geodesic_distance) if env.sim.pathfinder.find_path(path) else math.inf


def survey_arclength(env, positions):
    steps = [0.0 if np.array_equal(a, b) else geodesic(env, a, b)
             for a, b in zip(positions, positions[1:])]
    if not np.isfinite(steps).all():
        raise ValueError('Disconnected step in the recorded survey')
    return np.cumsum([0.0, *steps])


def nearest_survey_anchor(env, positions, point):
    # Straight-line distance is only a lower bound for pruning navmesh queries.
    # Stable ordering resolves ties from in-place turns in favor of the first view.
    lower = np.linalg.norm(positions - point, axis=1)
    best, gap = None, math.inf
    for index in np.argsort(lower, kind='stable'):
        if lower[index] > gap + 1e-6:
            break
        if index and np.array_equal(positions[index], positions[index-1]):
            continue
        distance = geodesic(env, positions[index], point)
        if distance < gap:
            best, gap = int(index), distance
    return best, gap


class RGBPrediction(LocalMap):
    """Splat observed colors, re-encode, and score with the feature MPC's visibility mask."""

    def __init__(self, rgb, depth, features, encoder):
        super().__init__(depth, features)
        self.rgb = rgb
        self.depth = depth
        self.encoder = encoder

    def render(self, pose):
        image, _ = render_rgb_check(self.rgb, self.depth, pose)
        patches, _ = self.encoder(image)
        mask, _ = self.visible_patches(pose)
        return patches, mask


def prepare_episode(env, episode, encoder):
    # Goal rendering and exclusion checks are evaluator operations. The survey
    # is a fixed action tape which can be played without knowing the goal.
    goal_rgb, _ = env.reset(episode['goal'])
    goal_position, goal_heading = np.array(env.position()), env.heading()
    initial_rgb, _ = env.reset(episode['start'])
    start_position = np.array(env.position())
    distance = geodesic(env, start_position, goal_position)
    direct = float(np.linalg.norm(start_position - goal_position))
    if abs(distance - episode['geodesic_m']) > .001 or abs(direct - episode['straight_line_m']) > .001:
        raise ValueError(f"Geodesic mismatch for {episode['id']}")

    graph = Graph()
    positions = []
    for key, rgb, _ in survey(env, episode):
        action = ACTIONS[key] if key is not None else None
        if np.array_equal(rgb, goal_rgb) or np.array_equal(rgb, initial_rgb):
            raise ValueError(f"Navigation start or goal image in survey for {episode['id']}")
        positions.append(env.position())
        if encoder is not None:
            patches, descriptor = encoder(rgb)
            graph.add(patches, descriptor, [action] if action else None)
    positions = np.array(positions)
    arclength = survey_arclength(env, positions)
    gaps = {}
    if not 0 <= episode['start_anchor'] < episode['goal_anchor'] < len(positions):
        raise ValueError(f"Invalid directed anchor order in {episode['id']}")
    for name, pose in [('start', start_position), ('goal', goal_position)]:
        anchor, gap = nearest_survey_anchor(env, positions, pose)
        if anchor != episode[name + '_anchor'] or not MIN_SURVEY_GAP <= gap <= MAX_SURVEY_GAP:
            raise ValueError(f"{name} outside survey offset bounds in {episode['id']}")
        gaps['min_survey_' + name + '_gap_m'] = gap
    along = arclength[episode['goal_anchor']] - arclength[episode['start_anchor']]
    if along < MIN_SURVEY_TRAVEL[episode['group']] or abs(along - episode['along_survey_m']) > .001:
        raise ValueError(f"Invalid along-survey separation in {episode['id']}")
    return graph, goal_rgb, goal_position, goal_heading, gaps


def run_trial(env, episode, graph, goal_features, goal_descriptor, goal_position, goal_heading,
              method, encoder):
    rgb, depth = env.reset(episode['start'])
    positions = [env.position()]
    planner = Planner(HORIZON)
    local_latencies = []
    actions = []
    graph_latency = None
    start_node = goal_node = None
    route = []
    termination = 'budget'
    if method != 'local_mpc':
        begin = perf_counter()
        _, descriptor = encoder(rgb)
        start_node, goal_node = graph.nearest(descriptor), graph.nearest(goal_descriptor)
        try:
            nodes = graph.route(start_node, goal_node)
            route = [action for _, edge in nodes for action in edge]
        except ValueError:
            # Retrieval can choose nodes in the wrong order on a directed survey.
            termination = 'no_route'
        graph_latency = (perf_counter() - begin) * 1000

    for index in range(0 if termination == 'no_route' else ACTION_BUDGET):
        if index < len(route):
            action = route[index]
        elif method == 'graph_replay':
            action = 'stop'
        else:
            begin = perf_counter()
            patches, _ = encoder(rgb)
            local = (RGBPrediction(rgb, depth, patches, encoder) if method == 'graph_rgb_mpc'
                     else LocalMap(depth, patches))
            action, _ = planner.plan(local, goal_features)
            local_latencies.append((perf_counter() - begin) * 1000)
        actions.append(action)
        if action == 'stop':
            termination = 'stop'
            break
        rgb, depth = env.step(action)
        positions.append(env.position())

    position_error = float(np.linalg.norm(positions[-1] - goal_position))
    heading_error = abs(math.degrees(math.remainder(env.heading() - goal_heading, 2 * math.pi)))
    _, final_descriptor = encoder(rgb)
    # DINO returns unit-normalized CLS descriptors. Clamp roundoff before subtraction.
    image_cosine_distance = 1.0 - float(np.clip(final_descriptor @ goal_descriptor, -1.0, 1.0))
    success = termination == 'stop' and position_error <= .30 + 1e-6 and heading_error <= 15 + 1e-4
    return dict(method=method, success=success, termination=termination, final_position_m=position_error,
                final_goal_dino_cosine_distance=image_cosine_distance,
                final_heading_deg=heading_error, actions=len(actions), motion_actions=len(positions)-1,
                travel_m=float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
                start_node=start_node, goal_node=goal_node, graph_actions=min(len(route), ACTION_BUDGET),
                graph_plan_ms=graph_latency,
                local_plan_ms=local_latencies, action_trace=actions)


def run_episode(env, episode, encoder):
    graph, goal_rgb, position, heading, gaps = prepare_episode(env, episode, encoder)
    result = dict(episode=episode['id'], split=episode['split'], group=episode['group'],
                  geodesic_m=episode['geodesic_m'], survey_actions=len(episode['survey']),
                  survey_start=episode['survey_start'], start=episode['start'], goal=episode['goal'],
                  straight_line_m=episode['straight_line_m'], along_survey_m=episode['along_survey_m'], **gaps)
    if encoder is not None:
        patches, descriptor = encoder(goal_rgb)
        result['methods'] = {
            method: run_trial(env, episode, graph, patches, descriptor, position, heading, method, encoder)
            for method in METHODS
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument('--split', choices=('val', 'test', 'all'))
    select.add_argument('--episode', help='One episode ID, e.g. val-short-01')
    parser.add_argument('--check-data', action='store_true', help='Verify surveys and goals without running policies')
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/mp3d_example')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/course_benchmark')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    episodes = [row for row in manifest['episodes']
                if args.split in (row['split'], 'all') or args.episode == row['id']]
    if not episodes:
        parser.error('Unknown episode ID')
    scene = manifest['scene']
    encoder = None if args.check_data else Dino()
    env = HabitatRoom(args.data_dir / scene / f'{scene}.glb', manifest['floor_height'],
                      args.data_dir / 'mp3d.scene_dataset_config.json')
    try:
        for episode in episodes:
            out = args.output / (episode['id'] + '.json')
            if not args.check_data and out.exists():
                raise FileExistsError(f'{out} exists. Choose a fresh --output directory.')
            result = run_episode(env, episode, encoder)
            if args.check_data:
                print(f"{episode['id']}: {result['along_survey_m']:.3f} m along survey; "
                      f"{result['geodesic_m']:.3f} m by shortest path", flush=True)
            else:
                args.output.mkdir(parents=True, exist_ok=True)
                with out.open('x', encoding='utf-8') as stream:
                    stream.write(json.dumps(result, indent=2) + '\n')
                print(out, flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
