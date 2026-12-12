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
does. graph_mpc_pose, the final method, searches the MPC's predicted-view loss
over holonomic candidate poses instead of action sequences, and a controller
(relative_pose.py) drives to the best pose: onto the start node, back onto the
route at periodic drift checks, and to the goal photo's pose. It uses the same
inputs as graph_mpc. All variants have the same total budget as graph_mpc.

map_planner is the classical comparison: a map-based planner on a SLAM map of the same tour
(map_planner.py). map_planner_oracle is that planner given the true goal and robot poses.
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
from export_results_mat import export_results
from map_planner import SlamMap, map_planner_trial
from navigation import Dino, Graph, LocalMap, Planner
import relative_pose as rp

CLOSED_LOOP = 'graph_closed_mpc'
ALIGNED = 'graph_align_mpc'
POSE_MPC = 'graph_mpc_pose'
MAP_PLANNER, MAP_ORACLE = 'map_planner', 'map_planner_oracle'
# graph_mpc_pose settings, tuned on the first 5 episodes per scan of configs/hm3d_minival_tours.
MPC_CONFIDENT_LOSS = .35  # an estimate counts only if its predicted loss is at most this...
MPC_CONTRAST = .01        # ...and no pose 0.5 m away predicts as well (a flat landscape finds nothing)
MPC_CANDIDATES = 5        # retrieved start nodes whose pose is searched; the best confident match is used
MPC_LOOKS = 6             # views, 60 degrees apart, searched for a start node before giving up
MPC_LOOK_TURNS = 23       # in-place turns allowed to find the goal photo when it is out of view
MPC_ALIGN_STEPS = 60      # most actions spent driving to the start node
MPC_APPROACH_STEPS = 80   # most actions spent driving to the goal photo's pose
MPC_CHECK_EVERY = 10      # recorded actions between drift checks during replay
MPC_CHECK_STEPS = 30      # most actions spent on one drift correction
MPC_DRIFT_M, MPC_DRIFT_YAW = .15, math.radians(10)
MPC_ALIGN_TOL = .15
MPC_HOLD = 1.5            # final approach: drive again once the goal drifts beyond 1.5 x tolerance
ALIGN_STEPS = 50  # most actions spent aligning with the start node before the route is replayed
LOOKAHEAD = 3    # route nodes ahead whose features are the servo target, matching the MPC horizon
WINDOW = 10      # route nodes searched when relocalizing; progress never moves backwards
STALL = 20       # actions without progress before the target is advanced anyway


def build_graph(env, trajectory, encoder, keep_features=False, slam_map=None):
    """Replay the tape with rendering. Patch features are kept (as float16) only for methods that servo to
    nodes. With slam_map (map_planner), every tour frame is also added to that metric map with its pose.

    Node positions and headings are returned for scoring only; no graph method receives them.
    """
    graph, positions, headings = Graph(), [], []

    def add(rgb, depth, action=None):
        patches, descriptor = encoder(rgb)
        graph.add(patches.astype(np.float16) if keep_features else None, descriptor, [action] if action else None)
        positions.append(env.position())
        headings.append(env.heading())
        if slam_map is not None:
            # The tour's start pose only fixes the map's coordinate frame; later poses come from odometry.
            slam_map.add(rgb, depth, action, start=(*positions[0], headings[0]))

    add(*env.reset(trajectory['start']))
    for key in trajectory['actions']:
        add(*env.step(ACTIONS[key]), ACTIONS[key])
    positions = np.array(positions)
    if np.abs(positions[-1] - trajectory['end_position']).max() > 1e-5:
        raise RuntimeError('Trajectory replay diverged; run collect_trajectories.py --check')
    if slam_map is not None:
        slam_map.finalize()
    return graph, positions, np.array(headings)


def mpc_pose_trial(env, episode, graph, goal_features, goal_descriptor, goal_position, goal_heading,
                   encoder, local_budget, noise=None):
    """graph_mpc_pose: graph_mpc's inputs, with the MPC searching holonomic target poses.

    Instead of scoring three-action sequences, the MPC scores candidate poses around the robot (+/-1.5 m,
    +/-45 degrees) by their predicted-view loss, which reaches targets beside and behind the robot.
    relative_pose.goto then drives to the best pose with forward and turn actions, re-estimating after
    every action. An estimate counts only if its loss is at most MPC_CONFIDENT_LOSS and stands out from
    poses 0.5 m away.

    0. Search the top MPC_CANDIDATES retrieved start nodes and keep the best confident match, turning in
       place to look for one if none is in view.
    1. Drive to the start node's pose.
    2. Replay the route. Every MPC_CHECK_EVERY recorded actions, estimate the node the robot should have
       reached and drive back onto it when it is more than MPC_DRIFT_M or MPC_DRIFT_YAW off.
    3. Drive to the goal photo's pose, turning in place to look for it if it is out of view, then STOP.
       If the goal is never estimated, the feature MPC takes over as in graph_mpc.
    """
    observations = TrialObservations(env, episode['id'], episode['start'], noise)
    rgb, depth = observations.rgb, observations.depth
    positions, actions, local_latencies = [env.position()], [], []
    begin = perf_counter()
    _, descriptor = encoder(rgb)
    start_node, goal_node = graph.nearest(descriptor), graph.nearest(goal_descriptor)
    termination, path, edges = 'budget', [], []

    def plan_route(start):
        route = graph.route(start, goal_node)
        return [start] + [node for node, _ in route], [edge for _, edge in route]

    try:
        path, edges = plan_route(start_node)
    except ValueError:
        termination = 'no_route'
    graph_latency = (perf_counter() - begin) * 1000
    recorded = sum(len(edge) for edge in edges)
    budget = recorded + local_budget   # also allows looking for a start node when there is no route yet
    stats = dict(align_actions=0, look_actions=0, start_verified=None, checks=0, corrections=0,
                 correction_actions=0, approach_actions=0, goal_estimated=False)
    handover = None

    def step(action):
        if len(actions) >= budget:
            return None
        actions.append(action)
        observation = observations.step(action)
        positions.append(env.position())
        return observation

    def timed(estimator):
        def estimate(rgb, depth, prior):
            began = perf_counter()
            result = estimator(rgb, depth, prior)
            local_latencies.append((perf_counter() - began) * 1000)
            return result
        return estimate

    search = Planner(HORIZON, coverage_weight=0.0)

    def local_map(rgb, depth):
        feats, _ = encoder(rgb)
        return LocalMap(depth, feats)

    def mpc_search(local, target_feats, prior=None):
        """The best pose for the target in the robot frame and its loss, or None if not confident."""
        pose, loss = search.search_pose(local, target_feats, prior)
        if loss > MPC_CONFIDENT_LOSS or search.pose_contrast(local, target_feats, pose, loss) < MPC_CONTRAST:
            return None, loss
        return pose, loss

    def mpc_estimate(target_feats):
        def estimate(rgb, depth, prior):
            local = local_map(rgb, depth)
            pose, _ = mpc_search(local, target_feats, prior)
            if pose is None and prior is not None:  # not near the prediction: search wider
                pose, _ = mpc_search(local, target_feats)
            if pose is None:  # target not found; the controller coasts on its motion prediction
                return None
            return float(pose[0]), float(pose[1]), float(pose[2])
        return timed(estimate)

    def verified_start(rgb, depth):
        """Among the start candidates retrieved for this view, the confident one with the lowest loss."""
        feats, view_descriptor = encoder(rgb)
        local = LocalMap(depth, feats)
        ranked = np.argsort(-(np.stack([node[1] for node in graph.nodes]) @ view_descriptor))
        best = None
        for node in (int(n) for n in ranked[:MPC_CANDIDATES]):
            try:
                graph.route(node, goal_node)
            except ValueError:
                continue
            began = perf_counter()
            pose, loss = mpc_search(local, graph.nodes[node][0].astype(np.float32))
            local_latencies.append((perf_counter() - began) * 1000)
            if pose is not None and (best is None or loss < best[1]):
                best = node, loss
        return best

    def to_node(node):
        return mpc_estimate(graph.nodes[node][0].astype(np.float32))

    after_graph = None
    # 0. Verify the start node, looking around in 60 degree turns if no candidate is found, and facing the
    # first view again if none is. Candidates without a route to the goal node are skipped, so this can
    # also recover from 'no_route'.
    chosen = None
    for look in range(MPC_LOOKS + 1):
        if look:
            for _ in range(4):
                observation = step('right')
                if observation is None:
                    break
                rgb, depth = observation
                stats['look_actions'] += 1
        if look == MPC_LOOKS:
            break
        chosen = verified_start(rgb, depth)
        if chosen:
            break
    stats['start_verified'] = chosen is not None
    if chosen and (chosen[0] != start_node or termination == 'no_route'):
        start_node, termination = chosen[0], 'budget'
        path, edges = plan_route(start_node)
        recorded = sum(len(edge) for edge in edges)
        budget = recorded + local_budget
    if termination != 'no_route':
        # 1. Onto the graph.
        rgb, depth, _, stats['align_actions'] = rp.goto(rgb, depth, to_node(start_node), step,
                                                        MPC_ALIGN_STEPS, MPC_ALIGN_TOL, reacquire=True)
        # 2. Replay with drift checks.
        for k, edge in enumerate(edges):
            if len(actions) >= budget:
                break
            remaining = sum(len(e) for e in edges[k:])
            if k and k % MPC_CHECK_EVERY == 0 and budget - len(actions) > remaining + MPC_CHECK_STEPS:
                stats['checks'] += 1
                estimate = to_node(path[k])
                # The robot should be near this node, so the search starts at the robot's own pose
                # (and widens when the node is not found there).
                offset = estimate(rgb, depth, (0., 0., 0.))
                if offset and (math.hypot(offset[0], offset[1]) > MPC_DRIFT_M or abs(offset[2]) > MPC_DRIFT_YAW):
                    stats['corrections'] += 1
                    rgb, depth, _, taken = rp.goto(rgb, depth, estimate, step, MPC_CHECK_STEPS, MPC_ALIGN_TOL,
                                                   reacquire=True)
                    stats['correction_actions'] += taken
            for action in edge:
                observation = step(action)
                if observation is None:
                    break
                rgb, depth = observation
        # Evaluation only: distance to the goal when the route hands over to the final approach.
        after_graph = float(np.linalg.norm(np.array(env.position()) - goal_position))

        # 3. To the goal photo's pose.
        handover = len(actions)
        rgb, depth, target, _ = rp.goto(rgb, depth, mpc_estimate(goal_features), step, MPC_APPROACH_STEPS, .15,
                                        reacquire=True, look=MPC_LOOK_TURNS, hold=MPC_HOLD)
        stats['approach_actions'] = len(actions) - handover
        stats['goal_estimated'] = target is not None
        if target is None:  # Fall back on the feature MPC toward the goal image, as graph_mpc does.
            planner = Planner(HORIZON)
            while len(actions) < budget:
                patches, _ = encoder(rgb)
                action, _ = planner.plan(LocalMap(depth, patches), goal_features)
                if action == 'stop':
                    break
                rgb, depth = step(action)
        if len(actions) < budget:
            actions.append('stop')
            termination = 'stop'

    position_error = float(np.linalg.norm(positions[-1] - goal_position))
    heading_error = abs(math.degrees(math.remainder(env.heading() - goal_heading, 2 * math.pi)))
    _, final_descriptor = encoder(observations.clean_rgb)
    success = termination == 'stop' and position_error <= .30 + 1e-6 and heading_error <= 15 + 1e-4
    return dict(method=POSE_MPC, success=success, termination=termination,
                final_position_m=position_error,
                final_goal_dino_cosine_distance=1.0 - float(np.clip(final_descriptor @ goal_descriptor, -1, 1)),
                final_heading_deg=heading_error, actions=len(actions), motion_actions=len(positions) - 1,
                travel_m=float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
                start_node=start_node, goal_node=goal_node, graph_actions=handover, recorded_route=recorded,
                after_graph_position_m=after_graph, graph_plan_ms=graph_latency, **stats,
                local_plan_ms=local_latencies, action_trace=actions)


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


def selected(record, args):
    episodes = record['episodes'][args.skip_episodes:]
    return episodes if args.episodes_per_scan is None else episodes[:args.episodes_per_scan]


def evaluate_scan(env, record, encoder, args, folder):
    slam_map = SlamMap() if {MAP_PLANNER, MAP_ORACLE} & set(args.methods) else None
    graph, positions, headings = build_graph(
        env, record['trajectory'], encoder,
        keep_features=bool({CLOSED_LOOP, ALIGNED, POSE_MPC, *EXTRA_METHODS} & set(args.methods)),
        slam_map=slam_map)
    if slam_map is not None:
        # Evaluation only: how far the map's odometry poses drifted from the true tour poses.
        drift = np.hypot(*(slam_map.poses[:, [0, 2]] - positions[:, [0, 2]]).T)
        print(f"{record['scan']}: map pose error max {drift.max():.3f} m horizontal, "
              f"{np.abs(slam_map.poses[:, 1] - positions[:, 1]).max():.3f} m height", flush=True)
    episodes = selected(record, args)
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
                          ALIGNED: partial(aligned_trial, align_coverage_weight=args.align_coverage_weight),
                          POSE_MPC: mpc_pose_trial,
                          MAP_PLANNER: partial(map_planner_trial, slam=slam_map, goal_rgb=goal_rgb),
                          MAP_ORACLE: partial(map_planner_trial, slam=slam_map, goal_rgb=goal_rgb,
                                              oracle=True)}.get(method)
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
    parser.add_argument('--methods', nargs='+', choices=(*METHODS, *EXTRA_METHODS, CLOSED_LOOP, ALIGNED, POSE_MPC,
                                                       MAP_PLANNER, MAP_ORACLE),
                        default=[POSE_MPC], help='Methods to run (default: graph_mpc_pose, the final method)')
    parser.add_argument('--scans', nargs='+', help='Subset of the dataset scans')
    parser.add_argument('--episodes-per-scan', type=int, help='Evaluate only the first N episodes of each scan')
    parser.add_argument('--skip-episodes', type=int, default=0,
                        help='Skip the first K episodes of each scan, e.g. to hold out the ones used for tuning')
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
    if args.skip_episodes < 0:
        parser.error('--skip-episodes cannot be negative')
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
        wanted = selected(record, args)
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
    if summary:
        print(f'Saved {export_results(args.output)}', flush=True)


if __name__ == '__main__':
    main()
