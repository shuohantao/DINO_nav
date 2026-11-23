"""Run DINO-Nav methods on a trajectory dataset from collect_trajectories.py.

Each scan's graph is built once from its trajectory tape: one node per
rendered view with its DINO descriptors, and one directed edge per recorded
action. Every episode then runs through benchmark.run_trial with the same
retrieval, routing, planner, and success test as the course benchmark. Graph
replay is followed by up to --local-budget local actions. Results are written
per episode, so an interrupted run resumes where it stopped.

graph_closed_mpc follows the same route closed-loop instead of replaying its
recorded actions: at every step it relocalizes along the route and runs the
feature MPC toward a node a few steps ahead. graph_align_mpc first runs the
feature MPC toward the start node's view, then replays the route as graph_mpc
does. Both have the same total budget as graph_mpc.

closed_loop (closed_loop_estimation.py) also follows the route closed-loop: it estimates the robot's pose on the
route from every view and steers toward a point ahead on the route. It runs through benchmark.run_trial
like the course methods, with the same budget.
"""
import argparse
from functools import partial
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from benchmark import (ACTIONS, DEPTH_EDGE_SPREAD_PX, DEPTH_EDGE_THRESHOLD_M, EXTRA_METHODS, HORIZON,
                       METHODS, PERTURBATIONS, ROOT, TrialObservations, load_perturbations, run_trial)
from collect_trajectories import available_scans, open_scan
from navigation import Dino, Graph, LocalMap, Planner

CLOSED_LOOP = 'graph_closed_mpc'
ALIGNED = 'graph_align_mpc'
ALIGN_STEPS = 50  # most actions spent aligning with the start node before the route is replayed
LOOKAHEAD = 3    # route nodes ahead whose features are the servo target, matching the MPC horizon
WINDOW = 10      # route nodes searched when relocalizing; progress never moves backwards
STALL = 20       # actions without progress before the target is advanced anyway


def build_graph(env, trajectory, encoder, keep_features=False):
    """Replay the tape with rendering. Patch features are kept (as float16) only for methods that servo to nodes.

    Node positions and headings are returned for scoring only; no method receives them.
    """
    graph, positions, headings = Graph(), [], []

    def add(rgb, action=None):
        patches, descriptor = encoder(rgb)
        graph.add(patches.astype(np.float16) if keep_features else None, descriptor, [action] if action else None)
        positions.append(env.position())
        headings.append(env.heading())

    rgb, _ = env.reset(trajectory['start'])
    add(rgb)
    for key in trajectory['actions']:
        rgb, _ = env.step(ACTIONS[key])
        add(rgb, ACTIONS[key])
    positions = np.array(positions)
    if np.abs(positions[-1] - trajectory['end_position']).max() > 1e-5:
        raise RuntimeError('Trajectory replay diverged; run collect_trajectories.py --check')
    return graph, positions, np.array(headings)


def aligned_trial(env, episode, graph, goal_features, goal_descriptor, goal_position, goal_heading,
                  encoder, local_budget, align_coverage_weight=0.0, noise=None):
    """graph_mpc plus a first phase that servos to the start node's view, so the replay starts on the graph.

    Alignment uses its own planner, by default without the coverage penalty that otherwise makes small
    corrective moves lose to STOP. The final goal-image MPC is unchanged.
    """
    observations = TrialObservations(env, episode['id'], episode['start'], noise)
    rgb, depth = observations.rgb, observations.depth
    positions, actions, local_latencies = [env.position()], [], []
    planner = Planner(HORIZON)
    aligner = Planner(HORIZON, coverage_weight=align_coverage_weight)
    begin = perf_counter()
    _, descriptor = encoder(rgb)
    start_node, goal_node = graph.nearest(descriptor), graph.nearest(goal_descriptor)
    termination, route = 'budget', []
    try:
        route = [action for _, edge in graph.route(start_node, goal_node) for action in edge]
    except ValueError:
        termination = 'no_route'
    graph_latency = (perf_counter() - begin) * 1000
    budget = 0 if termination == 'no_route' else len(route) + local_budget
    start_features = graph.nodes[start_node][0].astype(np.float32)
    align_actions = after_align = graph_actions = after_graph = None

    def plan(target, chooser):
        began = perf_counter()
        patches, _ = encoder(rgb)
        choice, _ = chooser.plan(LocalMap(depth, patches), target)
        local_latencies.append((perf_counter() - began) * 1000)
        return choice

    while len(actions) < budget:
        if align_actions is None:
            action = plan(start_features, aligner) if len(actions) < ALIGN_STEPS else 'stop'
            if action == 'stop':  # Aligned (or out of alignment steps): replay from here.
                align_actions, after_align = len(actions), (env.position(), env.heading())
                continue
        elif len(actions) < align_actions + len(route):
            action = route[len(actions) - align_actions]
        else:
            if graph_actions is None:
                graph_actions = len(actions)
                # Evaluation only: distance to the goal when replay hands over to the final MPC.
                after_graph = float(np.linalg.norm(np.array(env.position()) - goal_position))
            action = plan(goal_features, planner)
        actions.append(action)
        if action == 'stop':
            termination = 'stop'
            break
        rgb, depth = observations.step(action)
        positions.append(env.position())

    position_error = float(np.linalg.norm(positions[-1] - goal_position))
    heading_error = abs(math.degrees(math.remainder(env.heading() - goal_heading, 2 * math.pi)))
    _, final_descriptor = encoder(observations.clean_rgb)
    success = termination == 'stop' and position_error <= .30 + 1e-6 and heading_error <= 15 + 1e-4
    return dict(method=ALIGNED, success=success, termination=termination, final_position_m=position_error,
                final_goal_dino_cosine_distance=1.0 - float(np.clip(final_descriptor @ goal_descriptor, -1, 1)),
                final_heading_deg=heading_error, actions=len(actions), motion_actions=len(positions) - 1,
                travel_m=float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
                start_node=start_node, goal_node=goal_node, align_actions=align_actions,
                after_align_position=after_align, graph_actions=graph_actions, recorded_route=len(route),
                after_graph_position_m=after_graph, graph_plan_ms=graph_latency,
                local_plan_ms=local_latencies, action_trace=actions)


def closed_loop_trial(env, episode, graph, goal_features, goal_descriptor, goal_position, goal_heading,
                      encoder, local_budget, noise=None):
    """Same retrieval, route, final MPC, budget, and success test as graph_mpc; closed-loop route following."""
    observations = TrialObservations(env, episode['id'], episode['start'], noise)
    rgb, depth = observations.rgb, observations.depth
    positions, actions, local_latencies = [env.position()], [], []
    planner = Planner(HORIZON)
    begin = perf_counter()
    _, descriptor = encoder(rgb)
    start_node, goal_node = graph.nearest(descriptor), graph.nearest(goal_descriptor)
    termination, path, edges, recorded = 'budget', [], [], 0
    try:
        route = graph.route(start_node, goal_node)
        path = [start_node] + [node for node, _ in route]
        edges = [edge for _, edge in route]
        recorded = sum(len(edge) for edge in edges)
    except ValueError:
        termination = 'no_route'
    graph_latency = (perf_counter() - begin) * 1000
    budget = 0 if termination == 'no_route' else recorded + local_budget
    descriptors = np.stack([graph.nodes[node][1] for node in path]) if path else None
    progress, stalled, graph_actions, after_graph = 0, 0, None, None

    while len(actions) < budget:
        begin = perf_counter()
        patches, descriptor = encoder(rgb)
        if progress < len(path) - 1:
            best = progress + int(np.argmax(descriptors[progress:progress + WINDOW] @ descriptor))
            stalled = 0 if best > progress else stalled + 1
            progress = best
            if stalled >= STALL:
                progress, stalled = progress + 1, 0
        if progress < len(path) - 1:
            target = graph.nodes[path[min(progress + LOOKAHEAD, len(path) - 1)]][0].astype(np.float32)
            action, _ = planner.plan(LocalMap(depth, patches), target)
            if action == 'stop':
                # No candidate improves on the current view, e.g. when the target lies behind a
                # turn the local map cannot predict. Take the recorded action from the relocalized node.
                action = edges[progress][0]
        else:
            if graph_actions is None:
                graph_actions = len(actions)
                # Evaluation only: distance to the goal when route following hands over.
                after_graph = float(np.linalg.norm(np.array(env.position()) - goal_position))
            action, _ = planner.plan(LocalMap(depth, patches), goal_features)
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
    success = termination == 'stop' and position_error <= .30 + 1e-6 and heading_error <= 15 + 1e-4
    return dict(method=CLOSED_LOOP, success=success, termination=termination, final_position_m=position_error,
                final_goal_dino_cosine_distance=1.0 - float(np.clip(final_descriptor @ goal_descriptor, -1, 1)),
                final_heading_deg=heading_error, actions=len(actions), motion_actions=len(positions) - 1,
                travel_m=float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
                start_node=start_node, goal_node=goal_node, graph_actions=graph_actions, recorded_route=recorded,
                after_graph_position_m=after_graph, graph_plan_ms=graph_latency,
                local_plan_ms=local_latencies, action_trace=actions)


def evaluate_scan(env, record, encoder, args, folder):
    servoing = {CLOSED_LOOP, ALIGNED, *EXTRA_METHODS}  # methods that compare views with the nodes' patch features
    graph, positions, headings = build_graph(env, record['trajectory'], encoder,
                                             keep_features=bool(servoing & set(args.methods)))
    episodes = record['episodes'][:args.episodes_per_scan]
    for episode in episodes:
        path = folder / f"{episode['id']}.json"
        if path.exists():
            continue
        began = perf_counter()
        goal_rgb, _ = env.reset(episode['goal'])
        goal_position, goal_heading = np.array(env.position()), env.heading()
        goal_features, goal_descriptor = encoder(goal_rgb)
        env.reset(episode['start'])
        start_position = np.array(env.position())
        def trial_results(noise=None):
            results = {}
            for method in args.methods:
                custom = {CLOSED_LOOP: closed_loop_trial,
                          ALIGNED: partial(aligned_trial, align_coverage_weight=args.align_coverage_weight)}.get(method)
                if custom:
                    result = custom(env, episode, graph, goal_features, goal_descriptor, goal_position, goal_heading,
                                    encoder, args.local_budget, noise=noise)
                else:
                    result = run_trial(env, episode, graph, goal_features, goal_descriptor, goal_position,
                                       goal_heading, method, encoder, noise=noise, local_budget=args.local_budget)
                if 'follower' in result:
                    # Evaluation only: the true poses [x, -z, yaw] of the route's first and last node,
                    # to score closed_loop's pose estimates.
                    result['route_ends'] = [[round(float(value), 4) for value in
                                             (positions[node][0], -positions[node][2], headings[node])]
                                            for node in (result['start_node'], result['goal_node'])]
                aligned_at = result.pop('after_align_position', None)
                if aligned_at is not None:
                    # Evaluation only: how well alignment matched the start node's pose.
                    node, (where, heading) = result['start_node'], aligned_at
                    result['align_error_m'] = float(np.linalg.norm(np.array(where) - positions[node]))
                    result['align_heading_deg'] = abs(math.degrees(math.remainder(heading - headings[node], 2 * math.pi)))
                # Evaluation only: how far the retrieved nodes are from the true start and goal.
                for role, node, truth in [('start', result['start_node'], start_position),
                                          ('goal', result['goal_node'], goal_position)]:
                    result[f'{role}_node_error_m'] = (None if node is None
                                                      else float(np.linalg.norm(positions[node] - truth)))
                result['spl'] = (episode['geodesic_m'] / max(result['travel_m'], episode['geodesic_m'])
                                 if result['success'] else 0.0)
                results[method] = result
            return results

        results = trial_results()
        perturbed = {}
        for name, noise in args.conditions.items():
            print(f"{episode['id']}: running {name}", flush=True)
            perturbed[name] = trial_results(noise)
        row = dict(episode=episode['id'], scan=record['scan'], geodesic_m=episode['geodesic_m'],
                   along_trajectory_m=episode['along_trajectory_m'], start_anchor=episode['start_anchor'],
                   goal_anchor=episode['goal_anchor'], start=episode['start'], goal=episode['goal'],
                   local_budget=args.local_budget, seconds=round(perf_counter() - began, 1), methods=results)
        if perturbed:
            row['perturbations'] = perturbed
        write_report(path, row)
        for method, r in results.items():
            print(f"{episode['id']} {method}: {'SUCCESS' if r['success'] else 'fail':7s} {r['termination']:8s} "
                  f"pos {r['final_position_m']:6.2f} m  head {r['final_heading_deg']:5.1f} deg  "
                  f"goal node off {r['goal_node_error_m'] if r['goal_node_error_m'] is None else round(r['goal_node_error_m'], 2)} m  "
                  f"{r['actions']} actions  ({row['seconds']} s)", flush=True)


def write_report(path, report):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    pending.replace(path)


def write_perturbation_reports(folder, scan, conditions):
    if not conditions:
        return
    episodes = [json.loads(path.read_text()) for path in sorted(folder.glob(f'{scan}-*.json'))]
    for name, noise in conditions.items():
        rows = [dict(episode=row['episode'], scan=scan, nominal_report=f"{row['episode']}.json",
                     methods=row['perturbations'][name])
                for row in episodes if name in row.get('perturbations', {})]
        report = dict(combination=name, scene=scan, settings=vars(noise),
                      depth_edge_threshold_m=DEPTH_EDGE_THRESHOLD_M,
                      depth_edge_spread_px=DEPTH_EDGE_SPREAD_PX, episodes=rows)
        path = folder / f'perturbation-{name}.json'
        write_report(path, report)
        print(path, flush=True)


def summarize(output, methods):
    rows = [json.loads(p.read_text()) for p in sorted(output.glob('*/*.json'))
            if not p.name.startswith('perturbation-')]
    summary = {}
    for method in methods:
        trials = [(row['scan'], row['methods'][method]) for row in rows if method in row['methods']]
        if not trials:
            continue
        results = [r for _, r in trials]
        endings = {}
        for r in results:
            endings[r['termination']] = endings.get(r['termination'], 0) + 1
        latencies = [median(r['local_plan_ms']) for r in results if r['local_plan_ms']]
        retrieved = [r['goal_node_error_m'] for r in results if r['goal_node_error_m'] is not None]
        by_scan = {}
        for scan, r in trials:
            done = by_scan.setdefault(scan, [0, 0])
            done[0] += r['success']
            done[1] += 1
        summary[method] = dict(
            episodes=len(results), successes=sum(r['success'] for r in results),
            success_rate=round(sum(r['success'] for r in results) / len(results), 4),
            spl=round(float(np.mean([r['spl'] for r in results])), 4),
            median_final_position_m=round(median(r['final_position_m'] for r in results), 3),
            median_final_heading_deg=round(median(r['final_heading_deg'] for r in results), 1),
            median_actions=median(r['actions'] for r in results),
            median_travel_m=round(median(r['travel_m'] for r in results), 2),
            terminations=endings,
            goal_retrieved_within_1m=round(sum(e <= 1 for e in retrieved) / max(len(retrieved), 1), 4),
            median_goal_node_error_m=round(median(retrieved), 3) if retrieved else None,
            median_local_plan_ms=round(median(latencies), 1) if latencies else None,
            successes_by_scan={scan: f'{s}/{n}' for scan, (s, n) in sorted(by_scan.items())},
        )
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True, help='Output folder of collect_trajectories.py')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/mp3d_example',
                        help='Folder holding the scans, as used for collection')
    parser.add_argument('--dataset-config', type=Path, help='Required for MP3D; see collect_trajectories.py')
    parser.add_argument('--output', type=Path, required=True, help='Results folder; rerun the same command to resume')
    parser.add_argument('--methods', nargs='+', choices=(*METHODS, *EXTRA_METHODS, CLOSED_LOOP, ALIGNED),
                        default=['graph_mpc'])
    parser.add_argument('--scans', nargs='+', help='Subset of the dataset scans')
    parser.add_argument('--episodes-per-scan', type=int, help='Evaluate only the first N episodes of each scan')
    parser.add_argument('--local-budget', type=int, default=250,
                        help='Actions allowed after the graph route, including STOP (default: 250)')
    parser.add_argument('--align-coverage-weight', type=float, default=0.0,
                        help='graph_align_mpc: coverage penalty while aligning with the start node '
                             '(default 0; the final MPC keeps 0.4)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--perturbations', nargs='?', const=PERTURBATIONS, type=Path,
                      help='Run nominal and perturbation trials using the specified suite')
    mode.add_argument('--nominal-only', action='store_true', help='Run only nominal trials (default)')
    args = parser.parse_args()
    try:
        args.conditions = load_perturbations(args.perturbations) if args.perturbations else {}
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.local_budget < 1 or (args.episodes_per_scan is not None and args.episodes_per_scan < 1):
        parser.error('Budgets and episode counts must be positive')
    manifest = json.loads((args.dataset / 'manifest.json').read_text())
    scans = args.scans or manifest['scans']
    config = args.dataset_config or args.data_dir / 'mp3d.scene_dataset_config.json'
    scenes = SimpleNamespace(data_dir=args.data_dir, meshes=available_scans(args.data_dir),
                             dataset_config=config if config.is_file() else None)
    missing = [scan for scan in scans if scan not in scenes.meshes]
    if missing:
        parser.error(f'Scans not found under {args.data_dir}: {missing}')

    # Episode results do not depend on how many episodes run, so a subset run can later be extended.
    settings = dict(dataset=str(args.dataset), methods=args.methods, local_budget=args.local_budget)
    if ALIGNED in args.methods:
        settings['align_coverage_weight'] = args.align_coverage_weight
    if args.conditions:
        settings['perturbations'] = {name: vars(noise) for name, noise in args.conditions.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    saved = args.output / 'settings.json'
    if saved.exists() and json.loads(saved.read_text()) != settings:
        parser.error(f'{args.output} holds results for different settings; choose another --output')
    saved.write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')

    encoder = Dino()
    for scan in scans:
        record = json.loads((args.dataset / f'{scan}.json').read_text())
        folder = args.output / scan
        folder.mkdir(exist_ok=True)
        wanted = record['episodes'][:args.episodes_per_scan]
        if any(not (folder / f"{e['id']}.json").exists() for e in wanted):
            print(f'{scan}: building graph from {record["trajectory"]["steps"] + 1} views', flush=True)
            env = open_scan(scenes, scan)
            try:
                evaluate_scan(env, record, encoder, args, folder)
            finally:
                env.close()
        write_perturbation_reports(folder, scan, args.conditions)
    summary = summarize(args.output, args.methods)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
