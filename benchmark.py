"""Run the four matched course-project methods on the frozen episode manifest."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from closed_loop_estimation import ClosedLoopFollower
from navigation import STEP, TURN, Dino, Graph, HabitatRoom, LocalMap, Planner, render_rgb_check

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'configs/course_benchmark.json'
PERTURBATIONS = ROOT / 'configs' / 'perturbation.json'
METHODS = ('graph_mpc', 'local_mpc', 'graph_replay', 'graph_rgb_mpc')
EXTRA_METHODS = ('closed_loop',)  # run only when named with --methods
ACTIONS = {'F': 'forward', 'L': 'left', 'R': 'right'}
ACTION_BUDGET = 250
HORIZON = 3
MIN_SURVEY_TRAVEL = {'short': 0.75, 'long': 3.0}
MIN_SURVEY_GAP = 0.12
MAX_SURVEY_GAP = 0.60
DEPTH_EDGE_THRESHOLD_M = 0.15
DEPTH_EDGE_SPREAD_PX = 2.0


@dataclass(frozen=True)
class Perturbation:
    rgb_patch_radius_px: float = 0.0
    rgb_noise_max: float = 32.0
    rgb_patch_mean: float = 4.0
    depth_edge_noise_m: float = 0.0
    seed: int = 8803
    longitudinal_noise_m: float = 0.0
    lateral_noise_m: float = 0.0
    turn_noise_deg: float = 0.0
    rgb_model: str = 'blur'

    @property
    def enabled(self):
        return bool(self.depth_edge_noise_m or self.longitudinal_noise_m
                    or self.lateral_noise_m or self.turn_noise_deg
                    or (self.rgb_patch_radius_px and self.rgb_noise_max and self.rgb_patch_mean))

    def validate(self):
        if self.rgb_model not in ('blur', 'color_offset'):
            raise ValueError('rgb_model must be blur or color_offset')
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        for name, value in vars(self).items():
            if name not in ('seed', 'rgb_model') and (isinstance(value, bool) or not isinstance(value, (int, float))
                                   or not math.isfinite(value) or value < 0):
                raise ValueError(f'{name} must be a finite nonnegative number')
        if self.longitudinal_noise_m > STEP or self.turn_noise_deg > math.degrees(TURN):
            raise ValueError('longitudinal and turn noise must not exceed the nominal action size')
        if self.rgb_model == 'blur' and self.rgb_noise_max > 255:
            raise ValueError('rgb_noise_max must not exceed 255 for blur')

    def step(self, env, action, rng):
        # The same three random variates are drawn at each action index for every method.
        longitudinal, lateral, turn = rng.uniform(-1, 1, size=3)
        if action == 'forward' and (self.longitudinal_noise_m or self.lateral_noise_m):
            state = env.agent.get_state()
            yaw = env.heading()
            forward = STEP + longitudinal * self.longitudinal_noise_m
            sideways = lateral * self.lateral_noise_m
            offset = np.array([forward * math.sin(yaw) + sideways * math.cos(yaw), 0,
                               -forward * math.cos(yaw) + sideways * math.sin(yaw)])
            state.position = env.sim.pathfinder.try_step(state.position, state.position + offset)
        elif action in ('left', 'right') and self.turn_noise_deg:
            state = env.agent.get_state()
            turn_size = TURN + math.radians(turn * self.turn_noise_deg)
            yaw = env.heading() + (turn_size if action == 'right' else -turn_size)
            state.rotation = env.quat(-yaw, np.array([0., 1., 0.]))
        else:
            return env.step(action)
        env.agent.set_state(state, reset_sensors=False, infer_sensor_states=True)
        return env.observe()

    def rgb_frame(self, rgb, rng):
        height, width = rgb.shape[:2]
        noisy = rgb.astype(np.float32)
        count = rng.poisson(self.rgb_patch_mean)
        if not count:
            return rgb
        if self.rgb_model == 'blur':
            sigma = self.rgb_noise_max / 10
            blurred = gaussian_filter(noisy, (sigma, sigma, 0))
        for _ in range(count):
            cy, cx = rng.integers([height, width])
            radius = self.rgb_patch_radius_px
            ry, rx = radius * rng.uniform(0.8, 1.2, size=2)
            y0, y1 = max(0, math.floor(cy - ry)), min(height, math.ceil(cy + ry) + 1)
            x0, x1 = max(0, math.floor(cx - rx)), min(width, math.ceil(cx + rx) + 1)
            y, x = np.ogrid[y0:y1, x0:x1]
            profile = np.maximum(0, 1 - ((y - cy) / ry)**2 - ((x - cx) / rx)**2)
            patch = noisy[y0:y1, x0:x1]
            if self.rgb_model == 'blur':
                strength = rng.uniform(0.5, 1.0)
                patch += (blurred[y0:y1, x0:x1] - patch) * (strength * profile[..., None])
            else:
                offset = rng.uniform(-self.rgb_noise_max, self.rgb_noise_max, size=3)
                patch += profile[..., None] * offset
        return np.rint(np.clip(noisy, 0, 255)).astype(rgb.dtype)

    def depth_frame(self, depth, rng):
        valid = np.isfinite(depth) & (depth > 0)
        safe_depth = np.where(valid, depth, 0)
        edges = np.zeros(depth.shape, dtype=bool)
        for axis in (0, 1):
            values = np.swapaxes(safe_depth, 0, axis)
            usable = np.swapaxes(valid, 0, axis)
            boundary = (usable[1:] & usable[:-1]
                        & (np.abs(np.diff(values, axis=0)) >= DEPTH_EDGE_THRESHOLD_M))
            edge_view = np.swapaxes(edges, 0, axis)
            edge_view[1:] |= boundary
            edge_view[:-1] |= boundary
        samples = rng.standard_normal(depth.shape)
        if not edges.any():
            return depth
        distance, nearest = distance_transform_edt(~edges, return_indices=True)
        weight = np.exp(-0.5 * (distance / DEPTH_EDGE_SPREAD_PX)**2)
        signs = gaussian_filter(samples, DEPTH_EDGE_SPREAD_PX)
        # Use the nearest edge's error on both sides of the boundary and fade it out.
        offsets = self.depth_edge_noise_m * np.tanh(6 * signs[tuple(nearest)]) * weight
        noisy = depth.copy()
        noisy[valid] = np.maximum(np.minimum(depth[valid], 0.001), depth[valid] + offsets[valid])
        return noisy

    def observe(self, rgb, depth, rngs):
        if self.rgb_patch_radius_px and self.rgb_noise_max and self.rgb_patch_mean:
            rgb = self.rgb_frame(rgb, rngs[0])
        if self.depth_edge_noise_m:
            depth = self.depth_frame(depth, rngs[1])
        return rgb, depth


class TrialObservations:
    """Provide seeded trial observations and keep the clean RGB frame for scoring."""

    def __init__(self, env, episode_id, start, noise=None):
        self.env = env
        self.noise = noise
        if noise is not None:
            seed = np.random.SeedSequence([noise.seed, *episode_id.encode('utf-8')])
            self.rngs = [np.random.default_rng(stream) for stream in seed.spawn(3)]
        self._update(*env.reset(start))

    def _update(self, rgb, depth):
        self.clean_rgb = rgb
        self.rgb, self.depth = (rgb, depth) if self.noise is None else self.noise.observe(rgb, depth, self.rngs)

    def step(self, action):
        frame = (self.env.step(action) if self.noise is None
                 else self.noise.step(self.env, action, self.rngs[2]))
        self._update(*frame)
        return self.rgb, self.depth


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
              method, encoder, noise=None, local_budget=None):
    observations = TrialObservations(env, episode['id'], episode['start'], noise)
    rgb, depth = observations.rgb, observations.depth
    positions = [env.position()]
    planner = Planner(HORIZON)
    local_latencies = []
    actions = []
    graph_latency = None
    start_node = goal_node = None
    route = []
    route_nodes = []
    termination = 'budget'
    if method != 'local_mpc':
        begin = perf_counter()
        _, descriptor = encoder(rgb)
        start_node, goal_node = graph.nearest(descriptor), graph.nearest(goal_descriptor)
        try:
            nodes = graph.route(start_node, goal_node)
            route = [action for _, edge in nodes for action in edge]
            route_nodes = [start_node] + [node for node, _ in nodes]
        except ValueError:
            # Retrieval can choose nodes in the wrong order on a directed survey.
            termination = 'no_route'
        graph_latency = (perf_counter() - begin) * 1000

    follower = handover = None
    true_poses = []
    if method == 'closed_loop' and termination != 'no_route':
        # Gets the route's node ids and the goal features; never a pose, map or simulator.
        follower = ClosedLoopFollower(graph, route_nodes, goal_features, HORIZON)
    replay = [] if follower else route  # closed_loop executes the route itself, step by step

    # Long trajectory datasets replay hundreds of recorded actions, so they can give
    # the local controller its own budget after the route instead of one shared cap.
    budget = ACTION_BUDGET if local_budget is None else len(route) + local_budget
    for index in range(0 if termination == 'no_route' else budget):
        if index < len(replay):
            action = replay[index]
        elif method == 'graph_replay':
            action = 'stop'
        else:
            begin = perf_counter()
            if follower:
                patches, descriptor = encoder(rgb)
                action, info = follower.act(patches, descriptor, depth)
                if handover is None:
                    # Evaluation only: the true pose "x -z heading_deg" at each decision while it follows the
                    # route, to score its pose estimates, and where it handed over to the final MPC.
                    x, _, z = env.position()
                    true_poses.append(f'{x:.3f} {-z:.3f} {math.degrees(env.heading()):.1f}')
                    if info['mode'] == 'goal_mpc':
                        handover = (len(actions), float(np.linalg.norm(np.array(env.position()) - goal_position)))
            else:
                patches, _ = encoder(rgb)
                local = (RGBPrediction(rgb, depth, patches, encoder) if method == 'graph_rgb_mpc'
                         else LocalMap(depth, patches))
                action, _ = planner.plan(local, goal_features)
            local_latencies.append((perf_counter() - begin) * 1000)
        actions.append(action)
        if action == 'stop':
            termination = 'stop'
            break
        rgb, depth = observations.step(action)
        positions.append(env.position())

    position_error = float(np.linalg.norm(positions[-1] - goal_position))
    heading_error = abs(math.degrees(math.remainder(env.heading() - goal_heading, 2 * math.pi)))
    _, final_descriptor = encoder(observations.clean_rgb)
    # DINO returns unit-normalized CLS descriptors. Clamp roundoff before subtraction.
    image_cosine_distance = 1.0 - float(np.clip(final_descriptor @ goal_descriptor, -1.0, 1.0))
    success = termination == 'stop' and position_error <= .30 + 1e-6 and heading_error <= 15 + 1e-4
    result = dict(method=method, success=success, termination=termination, final_position_m=position_error,
                  final_goal_dino_cosine_distance=image_cosine_distance,
                  final_heading_deg=heading_error, actions=len(actions), motion_actions=len(positions)-1,
                  travel_m=float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
                  start_node=start_node, goal_node=goal_node, graph_actions=min(len(replay), budget),
                  graph_plan_ms=graph_latency,
                  local_plan_ms=local_latencies, action_trace=actions)
    if follower:
        # graph_actions: actions spent following the route. after_graph_position_m: distance to the goal then.
        # route_tape: the recorded actions it followed. follower: its own trace, for closed_loop_report.py.
        result.update(graph_actions=len(actions) if handover is None else handover[0], recorded_route=len(route),
                      after_graph_position_m=None if handover is None else handover[1],
                      route_tape=''.join(action[0].upper() for action in route),
                      follower=follower.record(), true_poses=true_poses)
    return result


def run_episode(env, episode, encoder, conditions=None, methods=METHODS):
    graph, goal_rgb, position, heading, gaps = prepare_episode(env, episode, encoder)
    result = dict(episode=episode['id'], split=episode['split'], group=episode['group'],
                  geodesic_m=episode['geodesic_m'], survey_actions=len(episode['survey']),
                  survey_start=episode['survey_start'], start=episode['start'], goal=episode['goal'],
                  straight_line_m=episode['straight_line_m'], along_survey_m=episode['along_survey_m'], **gaps)
    if encoder is not None:
        patches, descriptor = encoder(goal_rgb)
        result['methods'] = {
            method: run_trial(env, episode, graph, patches, descriptor, position, heading, method, encoder)
            for method in methods
        }
        for name, noise in (conditions or {}).items():
            result.setdefault('perturbations', {})[name] = {
                'settings': vars(noise),
                'depth_edge_threshold_m': DEPTH_EDGE_THRESHOLD_M,
                'depth_edge_spread_px': DEPTH_EDGE_SPREAD_PX,
                'methods': {
                    method: run_trial(env, episode, graph, patches, descriptor, position, heading,
                                      method, encoder, noise)
                    for method in methods
                },
            }
    return result


def load_perturbations(path):
    configs = json.loads(path.read_text())
    if not isinstance(configs, dict) or not configs:
        raise ValueError('Perturbation file must map combination names to settings')
    conditions = {}
    for name, settings in configs.items():
        if name == 'nominal' or not re.fullmatch(r'[a-zA-Z0-9_-]+', name) or not isinstance(settings, dict):
            raise ValueError(f'Invalid perturbation combination: {name!r}')
        noise = Perturbation(**settings)
        noise.validate()
        if not noise.enabled:
            raise ValueError(f'No perturbation enabled for {name!r}')
        conditions[name] = noise
    return conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument('--split', choices=('val', 'test', 'all'))
    select.add_argument('--episode', help='One episode ID, e.g. val-short-01')
    parser.add_argument('--check-data', action='store_true', help='Verify surveys and goals without running policies')
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/mp3d_example')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/course_benchmark')
    parser.add_argument('--methods', nargs='+', choices=METHODS + EXTRA_METHODS, default=list(METHODS),
                        help='Methods to run (default: the four baselines; closed_loop runs only when named)')
    parser.add_argument('--rgb-patch-radius-px', type=float, default=0.0,
                        help='Enable RGB noise with this typical patch radius in pixels')
    parser.add_argument('--rgb-noise-max', type=float, default=32.0,
                        help='RGB blur strength (0–255); Gaussian sigma is strength / 10 pixels')
    parser.add_argument('--rgb-patch-mean', type=float, default=4.0,
                        help='Mean of the Poisson-distributed RGB patch count per frame')
    parser.add_argument('--depth-edge-noise-m', type=float, default=0.0,
                        help='Enable depth-edge noise with this maximum offset in meters')
    parser.add_argument('--noise-seed', type=int, default=8803, help='Seed for sensor noise')
    parser.add_argument('--longitudinal-noise-m', type=float, default=0.0,
                        help='Maximum forward overshoot or undershoot in meters')
    parser.add_argument('--lateral-noise-m', type=float, default=0.0,
                        help='Maximum sideways drift per forward step in meters')
    parser.add_argument('--turn-noise-deg', type=float, default=0.0,
                        help='Maximum angular overshoot or undershoot per turn in degrees')
    parser.add_argument('--perturbations', nargs='?', const=PERTURBATIONS, type=Path,
                        help='Run all combinations from a JSON file (default: configs/perturbation.json)')
    args = parser.parse_args()
    noise = Perturbation(args.rgb_patch_radius_px, args.rgb_noise_max, args.rgb_patch_mean,
                         args.depth_edge_noise_m, args.noise_seed, args.longitudinal_noise_m,
                         args.lateral_noise_m, args.turn_noise_deg)
    try:
        noise.validate()
        if args.perturbations and noise != Perturbation():
            parser.error('Set perturbation parameters in the suite file when using --perturbations')
        conditions = load_perturbations(args.perturbations) if args.perturbations else {}
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if noise.enabled:
        conditions['custom'] = noise
    if args.check_data and conditions:
        parser.error('Perturbations require controller trials')
    manifest = json.loads(args.manifest.read_text())
    episodes = [row for row in manifest['episodes']
                if args.split in (row['split'], 'all') or args.episode == row['id']]
    if not episodes:
        parser.error('Unknown episode ID')
    condition_files = {name: args.output / f'perturbation-{name}.json' for name in conditions}
    if not args.check_data:
        for path in [*(args.output / f"{episode['id']}.json" for episode in episodes),
                     *condition_files.values()]:
            if path.exists():
                raise FileExistsError(f'{path} exists. Choose a fresh --output directory.')
    condition_results = {name: [] for name in conditions}
    scene = manifest['scene']
    encoder = None if args.check_data else Dino()
    env = HabitatRoom(args.data_dir / scene / f'{scene}.glb', manifest['floor_height'],
                      args.data_dir / 'mp3d.scene_dataset_config.json')
    try:
        for episode in episodes:
            out = args.output / (episode['id'] + '.json')
            result = run_episode(env, episode, encoder, conditions, args.methods)
            if args.check_data:
                print(f"{episode['id']}: {result['along_survey_m']:.3f} m along survey; "
                      f"{result['geodesic_m']:.3f} m by shortest path", flush=True)
            else:
                args.output.mkdir(parents=True, exist_ok=True)
                for name, paired in result.pop('perturbations', {}).items():
                    condition_results[name].append(dict(
                        episode=episode['id'], split=episode['split'], group=episode['group'],
                        nominal_report=out.name, methods=paired['methods']))
                    # Preserve the inline report for existing single-combination CLI runs.
                    if not args.perturbations:
                        result['perturbation'] = {**paired, 'sensor_noise': vars(noise)}
                with out.open('x', encoding='utf-8') as stream:
                    stream.write(json.dumps(result, indent=2) + '\n')
                print(out, flush=True)
        for name, out in condition_files.items():
            report = dict(combination=name, scene=scene, settings=vars(conditions[name]),
                          depth_edge_threshold_m=DEPTH_EDGE_THRESHOLD_M,
                          depth_edge_spread_px=DEPTH_EDGE_SPREAD_PX, episodes=condition_results[name])
            with out.open('x', encoding='utf-8') as stream:
                stream.write(json.dumps(report, indent=2) + '\n')
            print(out, flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
