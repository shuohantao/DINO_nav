"""Collect a directed visual graph, navigate, and compare with local MPC alone."""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from navigation import Dino, Graph, HabitatRoom, LocalMap, Planner, feature_loss

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/long_route.json')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/mp3d_example')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/long_route')
    parser.add_argument('--horizon', type=int, default=3)
    parser.add_argument('--action-budget', type=int, default=250)
    parser.add_argument('--collection-budget', type=int, default=400)
    parser.add_argument('--overwrite', action='store_true', help='Replace results in an existing nonempty output folder')
    args = parser.parse_args()
    if not 1 <= args.horizon <= 6:
        parser.error('--horizon must be between 1 and 6 (enumeration grows exponentially)')
    if args.action_budget < 1 or args.collection_budget < 1:
        parser.error('Action budgets must be positive')
    return args


def loss_to_goal(features, goal):
    return feature_loss(features, goal, np.ones((16, 16), bool))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def collect_graph(env, encoder, config, budget, output):
    # Navmesh guidance is confined to benchmark data collection, not inference.
    from habitat_sim.nav import GreedyGeodesicFollower

    graph = Graph()
    frames, depths, positions, actions = [], [], [], []
    rgb, depth = env.reset(config['start'])

    def record(action=None):
        nonlocal rgb, depth
        if action is not None:
            rgb, depth = env.step(action)
            actions.append(action)
        features, descriptor = encoder(rgb)
        graph.add(features, descriptor, [action] if action else None)
        frames.append(rgb.copy())
        depths.append(depth.copy())
        positions.append(env.position())

    record()
    follower = GreedyGeodesicFollower(
        env.sim.pathfinder, env.agent, goal_radius=config['collection_goal_radius'],
        forward_key='forward', left_key='left', right_key='right', stop_key=None,
    )
    for step in range(budget):
        action = follower.next_action_along(np.asarray(config['collection_destination']))
        if action is None:
            break
        record(action)
        if step % 25 == 0:
            print(f'Collected {len(graph.nodes)} nodes', flush=True)
    else:
        raise RuntimeError('Collection exceeded --collection-budget')
    for _ in range(24):
        angle = math.atan2(math.sin(config['goal'][2] - env.heading()),
                           math.cos(config['goal'][2] - env.heading()))
        if abs(angle) < math.pi / 24:
            break
        record('right' if angle > 0 else 'left')
    else:
        raise RuntimeError('Collection failed to align the goal heading')

    np.savez_compressed(
        output / 'collection.npz', rgb=np.stack(frames), depth=np.stack(depths),
        features=np.stack([node[0] for node in graph.nodes]),
        descriptors=np.stack([node[1] for node in graph.nodes]), positions_eval=np.array(positions),
    )
    save_json(output / 'edges.json', graph.edges)
    save_json(output / 'episode.json', {
        **config, 'actions': actions,
        'collection_note': 'Navmesh-guided executed collection, then turn inward toward the held-out image goal.',
    })
    return graph, frames[0]


def run_trial(env, encoder, graph, config, initial_rgb, goal_data, variant, args):
    goal_rgb, goal_features, goal_descriptor, goal_position, goal_heading, initial_geodesic = goal_data
    folder = args.output / variant
    folder.mkdir(exist_ok=True)
    rgb, depth = env.reset(config['start'])
    features, descriptor = encoder(rgb)
    if not np.array_equal(rgb, initial_rgb):
        raise RuntimeError('The trial failed to reproduce the collection start image')
    start_node = graph.nearest(descriptor)
    goal_node = graph.nearest(goal_descriptor)
    states = dict(initial_rgb=rgb.copy(), initial_dino=features.copy(), goal_rgb=goal_rgb, goal_dino=goal_features)
    frames, patches, positions = [rgb.copy()], [features.copy()], [env.position()]
    phases, trace = ['Initial bedroom view'], []
    initial_loss = loss_to_goal(features, goal_features)
    route = graph.route(start_node, goal_node) if variant == 'graph_mpc' else []
    graph_actions = sum(len(actions) for _, actions in route)
    if graph_actions >= args.action_budget:
        raise ValueError(f'--action-budget must exceed the {graph_actions} graph actions to allow local refinement')
    print(f'{variant}: node {start_node} -> {goal_node}, {graph_actions} recorded actions', flush=True)

    def record(phase, action, **details):
        nonlocal rgb, depth, features
        rgb, depth = env.step(action)
        features, _ = encoder(rgb)
        frames.append(rgb.copy())
        patches.append(features.copy())
        positions.append(env.position())
        label = f'Graph: {action} -> node {details["node"]}' if phase == 'graph' else f'Local MPC: {action}'
        phases.append(label)
        row = dict(phase=phase, action=action, position_eval=env.position(), **details)
        trace.append(row)
        return row

    for node, actions in route:
        for action in actions:
            record('graph', action, node=node)
    states.update(after_graph_rgb=rgb.copy(), after_graph_dino=features.copy())
    after_graph_error = float(np.linalg.norm(np.array(env.position()) - goal_position))
    planner = Planner(args.horizon)
    for step in range(args.action_budget - graph_actions):
        local = LocalMap(depth, features)
        calls = env.calls
        action, info = planner.plan(local, goal_features)
        assert env.calls == calls, 'MPC queried the simulator for lookahead'
        row = record('mpc', action, **info)
        loss = loss_to_goal(features, goal_features)
        row['actual_loss'] = loss
        print(variant, step, json.dumps(row), flush=True)
        if action == 'stop' or loss < .015:
            break

    states.update(final_rgb=rgb.copy(), final_dino=features.copy())
    np.savez_compressed(folder / 'states.npz', **states, execution_rgb=np.stack(frames),
                        execution_dino=np.stack(patches), positions_eval=np.array(positions))
    angle = math.atan2(math.sin(env.heading() - goal_heading), math.cos(env.heading() - goal_heading))
    # Ground-truth geometry below is evaluation only.
    path = env.hs.ShortestPath()
    path.requested_start, path.requested_end = np.array(env.position()), goal_position
    found = env.sim.pathfinder.find_path(path)
    report = dict(
        variant=variant, nodes=len(graph.nodes), start_node=start_node, goal_node=goal_node,
        initial_position_error_m=float(np.linalg.norm(np.array(positions[0]) - goal_position)),
        initial_geodesic_m=initial_geodesic, initial_feature_loss=initial_loss,
        after_graph_position_error_m=after_graph_error,
        final_position_error_m=float(np.linalg.norm(np.array(env.position()) - goal_position)),
        final_geodesic_m=float(path.geodesic_distance) if found else None,
        final_heading_error_deg=abs(math.degrees(angle)), final_feature_loss=loss,
        graph_actions=graph_actions, executed_motion_actions=sum(row['action'] != 'stop' for row in trace),
        travel_distance_m=float(np.linalg.norm(np.diff(np.array(positions), axis=0), axis=1).sum()),
        action_budget=args.action_budget, horizon=args.horizon, planner_simulator_queries=0,
        trace=trace, execution_phases=phases,
        limitations=['Navmesh-guided collection, not autonomous exploration', 'Deterministic camera-agent motion',
                     'Open-loop graph replay then local MPC', 'Single directed route, not a branching graph test'],
    )
    save_json(folder / 'report.json', report)
    return {key: value for key, value in report.items() if key not in ['trace', 'execution_phases']}


def main():
    args = parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    scene = args.data_dir / '17DRP5sb8fy/17DRP5sb8fy.glb'
    dataset = args.data_dir / 'mp3d.scene_dataset_config.json'
    if not scene.is_file() or not dataset.is_file():
        raise FileNotFoundError('Scene assets are missing. Run: python download_real_scene.py')
    if args.output.exists() and any(args.output.iterdir()) and not args.overwrite:
        raise FileExistsError(f'{args.output} is not empty; choose another --output or pass --overwrite')
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MAGNUM_LOG', 'quiet')
    os.environ.setdefault('HABITAT_SIM_LOG', 'quiet')
    encoder = Dino()
    env = HabitatRoom(scene, floor_height=config['floor_height'], dataset_config=dataset)
    try:
        graph, initial_rgb = collect_graph(env, encoder, config, args.collection_budget, args.output)
        goal_rgb, _ = env.reset(config['goal'])
        goal_features, goal_descriptor = encoder(goal_rgb)
        goal_position, goal_heading = np.array(env.position()), env.heading()
        env.reset(config['start'])
        path = env.hs.ShortestPath()
        path.requested_start, path.requested_end = np.array(env.position()), goal_position
        if not env.sim.pathfinder.find_path(path):
            raise RuntimeError('Start and goal are disconnected on the navigation mesh')
        goal_data = (goal_rgb, goal_features, goal_descriptor, goal_position, goal_heading, float(path.geodesic_distance))
        summary = {variant: run_trial(env, encoder, graph, config, initial_rgb, goal_data, variant, args)
                   for variant in ['graph_mpc', 'local_mpc']}
        save_json(args.output / 'summary.json', summary)
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()
