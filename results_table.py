"""Summarize benchmark.py output folders the way the README's Scoring section asks.

Examples
  python results_table.py outputs/course_test
  python results_table.py outputs/course_val outputs/closed_loop_v2=v2 --split val
  python results_table.py outputs/course_test --csv outputs/trials.csv

Each folder holds the <episode>.json files that benchmark.py writes. Give a folder as FOLDER=TAG
to suffix its method names with [TAG], so two runs of one method (two versions of closed_loop,
say) sit side by side. Splits are never pooled: val is for tuning, test for the reported numbers.

From the README: successes out of N overall and per route group, the paired difference between
methods, median final position and heading error across all trials, distance travelled, action
count, the median per-episode local decision time, and the three proposal targets.
Added here: a 95% interval on success, success under the usual 1 m ImageNav rule, SPL, the final
DINO distance to the goal image, how each trial ended, and an exact paired test.
"""
import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

BASELINES = ('graph_mpc', 'local_mpc', 'graph_replay', 'graph_rgb_mpc')  # benchmark.py order
SUCCESS_RADIUS_M = 0.30   # benchmark.py's rule: STOP within 0.30 m (straight line) and 15 degrees
LOOSE_RADIUS_M = 1.0      # the usual ImageNav rule: STOP within 1 m, heading ignored
GROUPS = ('short', 'long', 'all')
ENDINGS = ('success', 'stopped too far', 'stopped, heading off', 'out of actions', 'no route')
DINO = 'final_goal_dino_cosine_distance'
CSV_FIELDS = ('split', 'group', 'episode', 'method', 'success', 'success_1m', 'spl', 'ending', 'termination',
              'final_position_m', 'final_heading_deg', DINO, 'actions', 'motion_actions', 'travel_m', 'geodesic_m',
              'along_survey_m', 'plan_ms', 'graph_plan_ms', 'start_gap_m', 'goal_gap_m', 'start_node', 'goal_node',
              'graph_actions')


def wilson(k, n, z=1.959964):
    """95% Wilson score interval for k successes out of n."""
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


def mcnemar(only_a, only_b):
    """Exact two-sided McNemar p-value from the two discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def ending(trial):
    if trial['success']:
        return 'success'
    if trial['termination'] == 'stop':
        return 'stopped too far' if trial['final_position_m'] > SUCCESS_RADIUS_M + 1e-6 else 'stopped, heading off'
    return {'budget': 'out of actions', 'no_route': 'no route'}.get(trial['termination'], trial['termination'])


def load(specs):
    trials, seen = [], set()
    for spec in specs:
        folder, _, tag = spec.partition('=')
        files = sorted(Path(folder).glob('*.json'))
        if not files:
            raise SystemExit(f'No episode files in {folder}')
        for path in files:
            record = json.loads(path.read_text())
            for method, trial in record.get('methods', {}).items():
                name = f'{method}[{tag}]' if tag else method
                if (record['episode'], name) in seen:
                    raise SystemExit(f"{record['episode']} has two {name} results. Give one folder as FOLDER=TAG.")
                seen.add((record['episode'], name))
                trials.append(dict(trial, method=name, episode=record['episode'], split=record['split'],
                                   group=record['group'], geodesic_m=record['geodesic_m'],
                                   along_survey_m=record.get('along_survey_m'),
                                   start_gap_m=record.get('min_survey_start_gap_m'),
                                   goal_gap_m=record.get('min_survey_goal_gap_m')))
    for trial in trials:
        trial['success_1m'] = trial['termination'] == 'stop' and trial['final_position_m'] <= LOOSE_RADIUS_M
        trial['spl'] = float(trial['success']) * trial['geodesic_m'] / max(trial['geodesic_m'], trial['travel_m'])
        trial['ending'] = ending(trial)
        # The README compares per-episode medians of the local decision time.
        trial['plan_ms'] = float(np.median(trial['local_plan_ms'])) if trial['local_plan_ms'] else None
    return trials


def show(title, headers, rows):
    print(f'\n{title}')
    widths = [max(len(str(cell)) for cell in column) for column in zip(headers, *rows)]
    for line in [headers, ['-' * w for w in widths], *rows]:
        print('  '.join(str(cell).ljust(w) for cell, w in zip(line, widths)).rstrip())


def median(values, digits):
    values = [v for v in values if v is not None]
    return f'{np.median(values):.{digits}f}' if values else '-'


def summary(trials, methods):
    rows = []
    for group in GROUPS:
        for method in methods:
            subset = [t for t in trials if t['method'] == method and group in (t['group'], 'all')]
            if not subset:
                continue
            n, k = len(subset), sum(t['success'] for t in subset)
            low, high = wilson(k, n)
            error = [t['final_position_m'] for t in subset]
            q1, q3 = np.percentile(error, [25, 75])
            rows.append([group, method, f'{k}/{n}', f'{100 * low:.0f}-{100 * high:.0f}%',
                         f"{sum(t['success_1m'] for t in subset)}/{n}",
                         f"{np.mean([t['spl'] for t in subset]):.2f}",
                         f'{np.median(error):.2f} [{q1:.2f}, {q3:.2f}]',
                         median([t['final_heading_deg'] for t in subset], 0),
                         median([t.get(DINO) for t in subset], 3),
                         median([t['travel_m'] for t in subset], 2),
                         median([t['actions'] for t in subset], 0),
                         median([t['plan_ms'] for t in subset], 0)])
    return rows


def endings(trials, methods):
    rows = []
    for method in methods:
        subset = [t for t in trials if t['method'] == method]
        rows.append([method, len(subset)] + [sum(t['ending'] == name for t in subset) for name in ENDINGS])
    return rows


def paired(trials, methods):
    by_key = {(t['method'], t['episode']): t for t in trials}
    rows = []
    for a, b in combinations(methods, 2):
        shared = sorted({e for m, e in by_key if m == a} & {e for m, e in by_key if m == b})
        if not shared:
            continue
        pairs = [(by_key[a, e], by_key[b, e]) for e in shared]
        only_a = sum(x['success'] and not y['success'] for x, y in pairs)
        only_b = sum(y['success'] and not x['success'] for x, y in pairs)
        both = sum(x['success'] and y['success'] for x, y in pairs)
        same = sum(x['action_trace'] == y['action_trace'] for x, y in pairs)
        rows.append([a, b, len(pairs), only_a, only_b, both, len(pairs) - only_a - only_b - both,
                     f'{only_a - only_b:+d}', f'{same}/{len(pairs)}', f'{mcnemar(only_a, only_b):.3f}'])
    return rows


def targets(trials):
    """README: at least 24/30 full-method successes, six more than local MPC, lower median error than replay."""
    by_key = {(t['method'], t['episode']): t for t in trials}
    needed = ('graph_mpc', 'local_mpc', 'graph_replay')
    shared = sorted(set.intersection(*({e for m, e in by_key if m == name} for name in needed)))
    if not shared:
        return []
    n = len(shared)
    wins = {name: sum(by_key[name, e]['success'] for e in shared) for name in needed}
    error = {name: float(np.median([by_key[name, e]['final_position_m'] for e in shared])) for name in needed}
    need, lead = math.ceil(.8 * n - 1e-9), math.ceil(.2 * n - 1e-9)
    verdict = {True: 'met', False: 'missed'}
    return [['Full method successes', f"{wins['graph_mpc']}/{n}", f'at least {need}', verdict[wins['graph_mpc'] >= need]],
            ['Lead over local MPC', f"{wins['graph_mpc'] - wins['local_mpc']:+d}", f'at least +{lead}',
             verdict[wins['graph_mpc'] - wins['local_mpc'] >= lead]],
            ['Median final error', f"{error['graph_mpc']:.2f} m", f"below replay's {error['graph_replay']:.2f} m",
             verdict[error['graph_mpc'] < error['graph_replay']]]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', help='benchmark.py output folders, each optionally FOLDER=TAG')
    parser.add_argument('--split', choices=('val', 'test'), help='Only this split (default: each split found)')
    parser.add_argument('--csv', type=Path, help='Also write one row per trial to this file')
    args = parser.parse_args()
    trials = load(args.runs)
    if args.split:
        trials = [t for t in trials if t['split'] == args.split]
    if not trials:
        raise SystemExit('No trials to summarize')
    names = {t['method'] for t in trials}
    methods = [m for m in BASELINES if m in names] + sorted(names - set(BASELINES))
    for split in [s for s in ('val', 'test') if any(t['split'] == s for t in trials)]:
        subset = [t for t in trials if t['split'] == split]
        episodes = {t['episode']: t for t in subset}
        print(f'\n===== {split.upper()} split: {len(episodes)} episodes =====')
        show(f'Results (success = STOP within {SUCCESS_RADIUS_M} m and 15 deg; medians are over all trials)',
             ['Group', 'Method', 'Successes', '95% CI', 'Stop <=1 m', 'SPL', 'Pos err m [IQR]', 'Head deg',
              'DINO dist', 'Dist m', 'Actions', 'ms/decision'], summary(subset, methods))
        ratios = [min(1.0, t['geodesic_m'] / t['along_survey_m']) for t in episodes.values() if t['along_survey_m']]
        if ratios:
            print(f'SPL ceiling for a run that follows the survey exactly: about {np.mean(ratios):.2f}')
        show('How trials ended', ['Method', 'N', *ENDINGS], endings(subset, methods))
        show('Paired on the same episodes (A - B = difference in successes; p from the exact McNemar test)',
             ['A', 'B', 'N', 'A only', 'B only', 'Both', 'Neither', 'A - B', 'Same actions', 'p'],
             paired(subset, methods))
        rows = targets(subset) if split == 'test' else []
        if rows:
            show('Proposal targets from the README (thresholds are 24/30 and 6/30, scaled to N)',
                 ['Target', 'Result', 'Needed', 'Verdict'], rows)
    if args.csv:
        with args.csv.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, CSV_FIELDS, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(trials)
        print(f'\nWrote {len(trials)} trial rows to {args.csv}')


if __name__ == '__main__':
    main()
