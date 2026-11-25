"""How well did closed_loop know where it was? Scores its pose estimates against the true poses of a run.

Examples
  python closed_loop_report.py outputs/five_val                          a benchmark.py run with closed_loop
  python closed_loop_report.py outputs/hm3d_five                         an evaluate_trajectories.py run
  python closed_loop_report.py outputs/hm3d_five --condition all_combined     one perturbation condition
  python closed_loop_report.py outputs/five_val --episode val-long-01    also list every look of one episode

benchmark.py and evaluate_trajectories.py save, for closed_loop only, the follower's own trace and the true
pose at each of its decisions. The method itself never sees a true pose. One row per episode:

  right, ahead, turn  where the robot really started, seen from the route's first node (the retrieved start
                      node): metres to its right, metres ahead of it, degrees turned. '!' marks a start
                      outside the follower's grid of start guesses, which it can then never find.
  around              turns it made at the start while looking around, before any look had fitted
  looks, used         views compared with the survey, and how many of them counted: a look counts only when
                      some guess fits it well (see USEFUL in closed_loop_estimation.py)
  side, along         the estimated position minus the true one, across the route (+ = believed further right)
                      and along it (+ = believed further ahead): the median over the looks, in metres.
                      A median far from zero is a bias, not noise.
  worst               the largest position error of any look, in metres
  heading             looks whose estimated heading was within 7.5 degrees of the true one
  off route           the robot's true distance from the route's nearest node, median while following, in metres
  handover            where following ended: metres from the route's last node and degrees from its heading
  to goal (replay)    metres from the goal at that moment, next to graph_replay's final error when it was run:
                      both are "how close did the route bring the robot", before any goal MPC
  closed_mpc          the same distance for graph_closed_mpc, the other closed-loop follower, when it was run
                      ('-' if it never reached the end of the route)
  final               the benchmark's own outcome for closed_loop

Below the table:
  steps               how often a forward step really moved the robot less than it should have (it slid along
                      something), and how often the depth view had said the step was blocked
  measurement check   the trace keeps every start guess's cost for an episode's first looks. Was the best-fitting
                      guess of a look right, in the looks that counted and in those that did not? And how much
                      did a look count against the guess nearest the truth?
  head to head        closed_loop next to graph_closed_mpc, where both ran on the same episodes
  conditions          one line per perturbation condition, when the run has any

The route's nodes are placed by adding up its recorded actions, as the follower does. A trajectory run also
saves the true poses of the route's first and last node. 'map' is how far the last node really is from where
the recorded actions put it: above a few centimetres, a recorded step slid, and the errors here are that unsure.
"""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from closed_loop_estimation import ClosedLoopFollower, compose, dead_reckon, inverse, relative, turn_between

ROOT = Path(__file__).resolve().parent
KEYS = {'F': 'forward', 'L': 'left', 'R': 'right'}
OTHER = 'graph_closed_mpc'   # the other closed-loop follower, in evaluate_trajectories.py
FLAGS = ('confirmed', 'blocked', 'gave_up')   # words a line of the follower's trace can end with
ROUTE_METHODS = ('closed_loop', OTHER, 'graph_replay', 'graph_mpc')


def load(folder):
    """Every episode that ran closed_loop, by condition: {condition: {episode: the episode's trials by method}}."""
    conditions = {}
    for path in sorted(folder.glob('*.json')) + sorted(folder.glob('*/*.json')):
        record = json.loads(path.read_text())
        if not isinstance(record, dict):
            continue
        if 'combination' in record:                                   # a perturbation report: one condition
            for row in record['episodes']:
                conditions.setdefault(record['combination'], {})[row['episode']] = row['methods']
        elif 'episode' in record and isinstance(record.get('methods'), dict):
            conditions.setdefault('nominal', {})[record['episode']] = record['methods']
            for name, methods in record.get('perturbations', {}).items():
                conditions.setdefault(name, {})[record['episode']] = methods
            if 'perturbation' in record:                              # one condition given on the command line
                conditions.setdefault('custom', {})[record['episode']] = record['perturbation']['methods']
    conditions = {name: {episode: methods for episode, methods in sorted(trials.items()) if 'closed_loop' in methods}
                  for name, trials in conditions.items()}
    return {name: trials for name, trials in conditions.items() if trials}


class Surveys:
    """The survey tapes of a benchmark.py run, read from its manifest only when a trial needs them."""

    def __init__(self, manifest):
        self.manifest, self.rows = manifest, None

    def ends(self, episode, trial):
        """True poses [x, z, yaw] of the route's first and last node."""
        if 'route_ends' in trial:                                     # evaluate_trajectories.py saved them
            return np.array(trial['route_ends'], dtype=float)
        if self.rows is None:
            self.rows = {row['id']: row for row in json.loads(self.manifest.read_text())['episodes']}
        row = self.rows[episode]                                      # the survey has no slid steps: add up its tape
        tape = dead_reckon([KEYS[key] for key in row['survey']], start=row['survey_start'][:3])
        return tape[[trial['start_node'], trial['goal_node']]]


def pose(line):
    """A saved true pose 'x z heading_deg' as [x, z, yaw]."""
    x, z, heading = (float(value) for value in line.split())
    return np.array([x, z, np.radians(heading)])


def score(trial, ends):
    """Compare every estimate with the truth, both on the follower's own map of the route."""
    first, last = ends
    believed = dead_reckon([KEYS[key] for key in trial['route_tape']])    # its first node is the origin
    truths = [relative(first, pose(line)) for line in trial['true_poses']]
    start = truths[0].copy()
    start[2] = np.radians(round(float(np.degrees(turn_between(0.0, start[2])))) + 0.0)   # whole degrees, and no -0
    reach, turn = ClosedLoopFollower.OFFSETS.max() + 1e-6, ClosedLoopFollower.TURNS.max() + np.radians(0.06)
    inside = bool(abs(start[0]) <= reach and abs(start[1]) <= reach and abs(start[2]) <= turn)
    rows = []
    for step, (line, truth) in enumerate(zip(trial['follower']['steps'], truths)):
        mode, at, node, scored, x, z, heading, *rest = line.split()
        best = None
        if rest and rest[0] not in FLAGS:                                 # the lowest cost of the look ('-' = no look)
            best, rest = (None if rest[0] == '-' else float(rest[0])), rest[1:]
        estimate = [float(x), float(z), np.radians(float(heading))]
        seen, real = relative(believed[int(at)], estimate), relative(believed[int(at)], truth)
        gaps = np.hypot(believed[:, 0] - truth[0], believed[:, 1] - truth[1])
        action = trial['action_trace'][step] if step < len(trial.get('action_trace', ())) else '?'
        moved = None                                                      # how far the action really moved the robot
        if step + 1 < len(truths):
            moved = float(np.hypot(*(truths[step + 1][:2] - truth[:2])))
        rows.append(dict(step=step, mode=mode, at=int(at), node=node, scored=int(scored), side=seen[0] - real[0],
                         along=seen[1] - real[1], turn=float(np.degrees(turn_between(real[2], seen[2]))),
                         off_route=float(gaps.min()), best=best, used='confirmed' in rest, blocked='blocked' in rest,
                         gave_up='gave_up' in rest, action=action, moved=moved, truth=truth))
    handover = None
    if trial.get('after_graph_position_m') is not None:                  # the last saved pose is the handover
        where = pose(trial['true_poses'][-1])
        handover = (float(np.hypot(where[0] - last[0], where[1] - last[1])),
                    abs(float(np.degrees(turn_between(last[2], where[2])))))
    map_error = float(np.hypot(*(relative(first, last)[:2] - believed[-1][:2])))
    return dict(start=start, inside=inside, rows=rows, handover=handover, map_error=map_error, nodes=len(believed))


def measurement_check(trial, rows):
    """What each fully recorded look said, checked against the truth. One dict per look.

    The start guesses form a grid of (metres right, metres ahead, turn) around the route's first node, and the trace
    keeps every guess's cost for the first looks. The true pose at a look, taken back along the actions the robot has
    done since the start, is the start guess that would have been exactly right for that look.
    """
    follower = ClosedLoopFollower
    offsets, turns = follower.OFFSETS, follower.TURNS
    shape = (len(offsets), len(offsets), len(turns))
    looks = [row for row in rows if row['scored']]
    done = dead_reckon([action for action in trial.get('action_trace', [])[:len(rows) - 1]])
    checks = []
    for row, line in zip(looks, trial['follower']['costs']):
        tokens = line.split()
        if len(tokens) != int(np.prod(shape)) or row['step'] >= len(done):
            continue                                                  # a run made with another grid of guesses
        costs = np.array([np.nan if token == '-' else float(token) for token in tokens]).reshape(shape)
        costs = np.minimum(costs, follower.NOTHING)                   # as the belief counts them
        start = compose(row['truth'], inverse(done[row['step']]))     # the start that is exactly right for this look
        reach = offsets.max() + (offsets[1] - offsets[0]) / 2
        if abs(start[0]) > reach or abs(start[1]) > reach or abs(turn_between(0.0, start[2])) > turns.max() + np.radians(7.5):
            continue                                                  # the truth is not among the guesses
        right, ahead = (int(np.argmin(np.abs(offsets - start[axis]))) for axis in (0, 1))
        turn = int(np.argmin(np.abs(turn_between(start[2], turns))))
        lowest = float(np.nanmin(costs))
        best = np.unravel_index(int(np.nanargmin(costs)), shape)
        truth_cost = costs[right, ahead, turn]
        checks.append(dict(used=lowest <= follower.USEFUL, lowest=lowest, heading=bool(best[2] == turn),
                           distance=float(np.hypot(offsets[best[0]] - start[0], offsets[best[1]] - start[1])),
                           against=None if np.isnan(truth_cost) else float(truth_cost - lowest)))
    return checks


def after_route(trial):
    """Metres from the goal when a method's route phase ended. Its final error if that phase never ended."""
    reached = trial.get('after_graph_position_m')
    return trial['final_position_m'] if reached is None else reached


def report(trials, surveys, listed=None):
    """Score one condition. Returns (table lines, totals, measurement-check rows)."""
    table, checks = [], []
    totals = dict(side=[], along=[], right=0, looks=0, used=0, outside=0, handover=[], episodes=0, success=0,
                  all=len(trials), slid=0, forward=0, short=0, blocked=0, blocked_moved=0, around=[])
    for episode, methods in trials.items():
        trial, replay, other = methods['closed_loop'], methods.get('graph_replay'), methods.get(OTHER)
        if not trial.get('true_poses'):
            table.append(f"{episode:18s} nothing was followed ({trial['termination']}): retrieved start node "
                         f"{trial['start_node']}, goal node {trial['goal_node']}")
            continue
        scored = score(trial, surveys.ends(episode, trial))
        start, inside, rows = scored['start'], scored['inside'], scored['rows']
        totals['episodes'] += 1
        totals['success'] += trial['success']
        totals['outside'] += not inside
        totals['slid'] += scored['map_error'] > 0.05
        checks += measurement_check(trial, rows)
        steps = [row for row in rows if row['action'] == 'forward' and row['moved'] is not None]
        totals['forward'] += len(steps)
        totals['short'] += sum(row['moved'] < 0.14 for row in steps)
        totals['blocked'] += sum(row['blocked'] for row in steps)
        totals['blocked_moved'] += sum(row['blocked'] and row['moved'] >= 0.14 for row in steps)
        around = sum(row['mode'] == 'look' for row in rows)
        totals['around'].append(around)
        if listed == episode:
            print(f"{episode}: route of {scored['nodes']} nodes. The robot started {start[0]:+.2f} m to the right of "
                  f'the first node, {start[1]:+.2f} m ahead of it, turned {np.degrees(start[2]):+.0f} deg'
                  + ('.' if inside else ': outside the grid of start guesses.'))
            print("'node' is the survey node the best guess was compared with, counted from the route's first node. "
                  "'moved' is how far the action really moved the robot.")
            print('step mode     at node scored  cost used   side m  along m  turn deg  off route m  action   moved cm')
            for row in rows:
                cost = '-' if row['best'] is None else format(row['best'], '.3f')
                moved = '' if row['moved'] is None or row['action'] != 'forward' else format(100 * row['moved'], '8.0f')
                print(f"{row['step']:4d} {row['mode']:8s} {row['at']:3d} {row['node']:>4s} {row['scored']:6d} {cost:>5s} "
                      f"{'yes' if row['used'] else '':4s} {row['side']:+8.2f} {row['along']:+8.2f} {row['turn']:+9.0f} "
                      f"{row['off_route']:12.2f}  {row['action']:8s}{moved}"
                      f"{'  the depth said blocked' if row['blocked'] else ''}{'  gave up' if row['gave_up'] else ''}")
            print()
        text = (f"{episode:18s} {start[0]:+5.2f} {start[1]:+5.2f} {np.degrees(start[2]):+5.0f} {' ' if inside else '!'} "
                f"{around:6d} ")
        seen = [row for row in rows if row['scored']]
        if seen:
            right = sum(abs(row['turn']) < 7.5 for row in seen)
            used = sum(row['used'] for row in seen)
            totals['side'] += [abs(row['side']) for row in seen]
            totals['along'] += [abs(row['along']) for row in seen]
            totals['right'] += right
            totals['looks'] += len(seen)
            totals['used'] += used
            worst = max(np.hypot(row['side'], row['along']) for row in seen)
            following = [row['off_route'] for row in rows if row['mode'] == 'follow'] or [rows[0]['off_route']]
            text += (f" {len(seen):5d} {used:5d} {median(row['side'] for row in seen):+6.2f} "
                     f"{median(row['along'] for row in seen):+6.2f} {worst:5.2f} {f'{right}/{len(seen)}':>9s} "
                     f"{median(following):9.2f} ")
        else:
            text += f" {0:5d} {0:5d} {'-':>6s} {'-':>6s} {'-':>5s} {'-':>9s} {'-':>9s} "
        if scored['handover']:
            gap, turned = scored['handover']
            totals['handover'].append(gap)
            gave_up = any(row['gave_up'] for row in rows)
            text += f" {gap:5.2f} m {turned:3.0f} deg{'*' if gave_up else ' '} {trial['after_graph_position_m']:8.2f}"
        else:
            text += f" {'never':>14s}  {'-':>8s}"
        text += f" ({replay['final_position_m']:5.2f})" if replay else f" {'':7s}"
        if other:
            reached = other.get('after_graph_position_m')
            text += f"  {'-' if reached is None else format(reached, '.2f'):>10s}"
        if 'route_ends' in trial:
            text += f"  {scored['map_error']:5.2f}"
        text += (f"  {'SUCCESS' if trial['success'] else trial['termination']:8s} {trial['final_position_m']:5.2f} m "
                 f"{trial['final_heading_deg']:3.0f} deg  {trial['actions']} actions")
        table.append(text)
    return table, totals, checks


def head_to_head(trials):
    """closed_loop next to the other route-following methods, on the episodes where graph_closed_mpc also ran."""
    duels = [methods for methods in trials.values() if OTHER in methods]
    lines = []
    for name in ROUTE_METHODS if duels else ():
        results = [methods[name] for methods in duels if name in methods]
        if not results:
            continue
        routed = [trial for trial in results if trial['termination'] != 'no_route']
        ended = [trial for trial in routed if name in ('graph_replay', 'graph_mpc')
                 or trial.get('after_graph_position_m') is not None]
        spent = [trial['graph_actions'] for trial in ended if trial.get('graph_actions') is not None]
        if not routed:
            continue
        reached = 'as replay' if name == 'graph_mpc' else f'{median(after_route(trial) for trial in routed):.2f} m'
        lines.append(f"  {name:17s} {reached:>15s} {f'{len(ended)}/{len(routed)}':>16s} "
                     f"{format(median(spent), '.0f') if spent else '-':>17s} "
                     f"{median(trial['final_position_m'] for trial in routed):10.2f} m "
                     f"{sum(trial['success'] for trial in results):>7d}/{len(results)}")
    return len(duels), lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path, help='Output folder of benchmark.py or evaluate_trajectories.py')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'configs/course_benchmark.json',
                        help='Episode manifest of a benchmark.py run (default: the course benchmark)')
    parser.add_argument('--condition', default='nominal', help='Which condition to list (default: nominal)')
    parser.add_argument('--episode', help='Also list every look of this episode')
    args = parser.parse_args()
    conditions = load(args.folder)
    if not conditions:
        raise SystemExit(f'No closed_loop results in {args.folder}')
    if args.condition not in conditions:
        raise SystemExit(f"No condition '{args.condition}' in {args.folder}. It has: {', '.join(conditions)}")
    follower, surveys = ClosedLoopFollower, Surveys(args.manifest)
    trials = conditions[args.condition]
    table, totals, checks = report(trials, surveys, args.episode)
    duels, duel_lines = head_to_head(trials)
    saved_ends = any('route_ends' in methods['closed_loop'] for methods in trials.values())

    if len(conditions) > 1:
        print(f'Condition: {args.condition}\n')
    print(f"{'episode':18s} {'right':>5s} {'ahead':>5s} {'turn':>5s}   {'around':>6s}  {'looks':>5s} {'used':>5s} "
          f"{'side':>6s} {'along':>6s} {'worst':>5s} {'heading':>9s} {'off route':>9s}  {'handover':>14s}  "
          f"{'to goal (replay)':>16s}"
          + (f"  {'closed_mpc':>10s}" if duels else '') + (f"  {'map':>5s}" if saved_ends else '') + '  final')
    print('\n'.join(table))
    print(f"\n{totals['episodes']} of {totals['all']} episodes followed a route, {totals['success']} successes.")
    if totals['looks']:
        print(f"Pose estimates over all {totals['looks']} looks: position off by {median(totals['side']):.2f} m across the "
              f"route and {median(totals['along']):.2f} m along it (median sizes);")
        print(f"  heading right in {totals['right']} looks ({100 * totals['right'] / totals['looks']:.0f}%). "
              f"{totals['used']} of the looks counted (lowest cost at most {follower.USEFUL}).")
        print(f"At the start the robot turned {median(totals['around']):.0f} times to look around (median; at most "
              f"{max(totals['around'])}) before a look fitted or it gave up looking after {follower.LOOK_AROUND}.")
    if totals['handover']:
        print(f"Following ended {median(totals['handover']):.2f} m from the route's last node (median of "
              f"{len(totals['handover'])}). * = gave up after {follower.PATIENCE} actions without progress.")
    if totals['outside']:
        print(f"{totals['outside']} of {totals['episodes']} starts were outside the grid of start guesses (!): more than "
              f"{follower.OFFSETS.max():.1f} m or {np.degrees(follower.TURNS.max()):.0f} deg from the retrieved start node.")
    if totals['slid']:
        print(f"{totals['slid']} routes have a last node more than 5 cm from where the recorded actions put it (map).")
    if totals['forward']:
        print(f"\nSteps: of {totals['forward']} forward steps while following, {totals['short']} really moved the robot "
              f"less than 14 cm (it slid along something). The estimate assumes every step is 15 cm.")
        print(f"  The depth view said the step was blocked before {totals['blocked']} of them; the robot still moved the "
              f"full step in {totals['blocked_moved']} of those.")
    if checks:
        used, unused = [row for row in checks if row['used']], [row for row in checks if not row['used']]
        print(f"\nMeasurement check on {len(checks)} looks: the first {follower.RECORD} of each episode, where the truth "
              f"was among the guesses. A look counts when its lowest cost is at most {follower.USEFUL}.")
        if used:
            print(f"  Counted: {len(used)}. The best-fitting guess had the true heading in "
                  f"{sum(row['heading'] for row in used)} of them and was {median(row['distance'] for row in used):.2f} m "
                  f"from the true position (median).")
            against = [row['against'] for row in used if row['against'] is not None]
            if against:
                print(f"    Such a look counted against the guess nearest the truth by {median(against):.3f} (median), at "
                      f"most {max(against):.3f}: tau = {follower.TAU} makes that {median(against) / follower.TAU:.1f} nats "
                      f"(at most {max(against) / follower.TAU:.1f}).")
            if len(against) < len(used):
                print(f"    In {len(used) - len(against)} of them the guess nearest the truth was no longer scored (it was "
                      f"more than {follower.KEEP:.0f} nats behind the best).")
        if unused:
            print(f"  Not counted: {len(unused)}. There the best-fitting guess had the true heading in "
                  f"{sum(row['heading'] for row in unused)}.")
    if duels:
        print(f"\nHead to head on the {duels} episodes where closed_loop and {OTHER} both ran. Medians over the episodes "
              "that had a route.")
        print("'After the route' is the distance to the goal when a method's route phase ended (its final error if "
              "that never happened).")
        print(f"  {'method':17s} {'after the route':>15s} {'reached the end':>16s} {'actions on route':>17s} "
              f"{'final error':>12s} {'successes':>10s}")
        print('\n'.join(duel_lines))
    if len(conditions) > 1:
        print("\nAll conditions (closed_loop; 'ended' is the median distance from the route's last node when following "
              "ended):")
        print(f"  {'condition':18s} {'followed':>9s} {'ended':>8s} {'side':>6s} {'along':>6s} {'heading':>8s} "
              f"{'after route':>12s} {'successes':>10s}" + (f"   {OTHER}: after route, successes" if duels else ''))
        for name in sorted(conditions, key=lambda name: (name != 'nominal', name)):
            _, sums, _ = report(conditions[name], surveys)
            results = [methods['closed_loop'] for methods in conditions[name].values()]
            routed = [trial for trial in results if trial['termination'] != 'no_route'] or results
            text = (f"  {name:18s} {sums['episodes']:>5d}/{sums['all']:<3d} "
                    f"{format(median(sums['handover']), '.2f') + ' m' if sums['handover'] else '-':>8s} "
                    f"{format(median(sums['side']), '.2f') if sums['looks'] else '-':>6s} "
                    f"{format(median(sums['along']), '.2f') if sums['looks'] else '-':>6s} "
                    f"{format(100 * sums['right'] / sums['looks'], '.0f') + '%' if sums['looks'] else '-':>8s} "
                    f"{median(after_route(trial) for trial in routed):10.2f} m "
                    f"{sum(trial['success'] for trial in results):>7d}/{len(results)}")
            others = [methods[OTHER] for methods in conditions[name].values() if OTHER in methods]
            if others:
                had_route = [trial for trial in others if trial['termination'] != 'no_route'] or others
                text += (f"   {median(after_route(trial) for trial in had_route):.2f} m, "
                         f"{sum(trial['success'] for trial in others)}/{len(others)}")
            print(text)


if __name__ == '__main__':
    main()
