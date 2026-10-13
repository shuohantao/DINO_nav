"""Check recorded graph replay and goal exclusion in a completed long-route run."""
import argparse
import json
from pathlib import Path

import numpy as np


def verify(run_dir):
    root = Path(run_dir)
    with np.load(root / 'collection.npz', allow_pickle=False) as archive:
        collection = {key: archive[key] for key in ['rgb', 'positions_eval']}
    with np.load(root / 'graph_mpc/states.npz', allow_pickle=False) as archive:
        states = {key: archive[key] for key in ['execution_rgb', 'positions_eval', 'goal_rgb']}
    report = json.loads((root / 'graph_mpc/report.json').read_text())
    config = json.loads((root / 'episode.json').read_text())
    count = report['graph_actions']

    # The reproducible demo records one directed chain starting at observation 0.
    if report['start_node'] != 0 or report['goal_node'] != count:
        raise ValueError('This verifier expects the demo directed chain starting at node 0')
    graph_trace = report['trace'][:count]
    if any(row['phase'] != 'graph' for row in graph_trace):
        raise AssertionError('Graph replay is not the initial execution phase')
    if [row['action'] for row in graph_trace] != config['actions'][:count]:
        raise AssertionError('Executed graph actions differ from collected actions')
    if not np.array_equal(states['execution_rgb'][:count + 1], collection['rgb'][:count + 1]):
        raise AssertionError('Graph replay RGB differs from collection')
    np.testing.assert_allclose(
        states['positions_eval'][:count + 1], collection['positions_eval'][:count + 1], atol=1e-6,
    )

    goal = np.array([config['goal'][0], states['positions_eval'][0, 1], -config['goal'][1]])
    gap = float(np.linalg.norm(collection['positions_eval'] - goal, axis=1).min())
    if gap <= 1e-4:
        raise AssertionError('Goal position was collected exactly')
    if any(np.array_equal(rgb, states['goal_rgb']) for rgb in collection['rgb']):
        raise AssertionError('Goal RGB is present in collection')
    result = dict(
        all_graph_execution_rgb_matches_collection=True,
        recorded_actions_match=True,
        goal_rgb_not_in_collection=True,
        nearest_collected_position_to_goal_m=gap,
    )
    (root / 'execution_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path('outputs/long_route'))
    args = parser.parse_args()
    verify(args.run_dir)


if __name__ == '__main__':
    main()
