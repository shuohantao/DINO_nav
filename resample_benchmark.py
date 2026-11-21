"""Freeze new navigation pairs on the existing directed Matterport3D surveys."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from matplotlib.path import Path as Polygon
import numpy as np

from benchmark import (MANIFEST, ROOT, MIN_SURVEY_GAP, MAX_SURVEY_GAP, MIN_SURVEY_TRAVEL,
                       geodesic, nearest_survey_anchor, survey, survey_arclength)
from navigation import HabitatRoom, TURN


def floor_regions(house):
    surfaces, vertices = {}, defaultdict(list)
    for line in house.read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == 'S' and fields[4] == 'F':
            surfaces[fields[1]] = int(fields[2])
        if fields and fields[0] == 'V' and fields[3] == 'F':
            vertices[fields[2]].append([float(v) for v in fields[4:6]])
    return [(surfaces[key], Polygon(points)) for key, points in vertices.items()]


def sample_candidates(env, positions, headings, regions, rng):
    # Draw a similar number of offsets per physical waypoint, even if the
    # survey recorded many in-place turns there.
    moving = np.r_[True, np.any(np.diff(positions, axis=0) != 0, axis=1)]
    candidates = []
    for waypoint in positions[moving]:
        for _ in range(20):
            radius = math.sqrt(rng.uniform(MIN_SURVEY_GAP**2, MAX_SURVEY_GAP**2))
            angle = rng.uniform(-math.pi, math.pi)
            guess = waypoint + radius * np.array([math.cos(angle), 0, math.sin(angle)])
            # Use the exact reset convention and precision of the released manifest.
            x, minus_z = round(float(guess[0]), 6), round(float(-guess[2]), 6)
            point = env.sim.pathfinder.snap_point(np.array([x, env.floor_height, -minus_z]))
            if not np.isfinite(point).all() or np.linalg.norm(point - guess) > .025:
                continue
            region = next((i for i, shape in regions if shape.contains_point((point[0], -point[2]))), None)
            if region is None:
                continue
            anchor, gap = nearest_survey_anchor(env, positions, point)
            if not MIN_SURVEY_GAP < gap < MAX_SURVEY_GAP:
                continue
            yaw = math.remainder(headings[anchor] + int(rng.integers(-2, 3)) * TURN, 2 * math.pi)
            candidates.append((anchor, region, [x, minus_z, round(yaw, 9)], point))
    return candidates


def resample_episode(env, row, regions, counts, rng):
    # The first edition used the survey origin as its trial start.
    origin = row.get('survey_start', row['start'])
    positions, headings = [], []
    for _ in survey(env, {**row, 'survey_start': origin}):
        positions.append(env.position())
        headings.append(env.heading())
    positions = np.array(positions)
    arc = survey_arclength(env, positions)
    group = row['group']
    pool = sample_candidates(env, positions, headings, regions, rng)
    anchors = np.array([p[0] for p in pool], dtype=int)
    rooms = np.array([p[1] for p in pool], dtype=int)
    thirds = np.minimum(2, (3 * arc[anchors] / arc[-1]).astype(int))
    # Balance goal progress within each split and route class where feasible.
    # Every admissible start is upstream on the recorded directed graph.
    for band in sorted(rng.permutation(3), key=lambda b: counts[b]):
        for goal_idx in rng.permutation(np.flatnonzero(thirds == band)):
            g, goal_room, goal, gp = pool[goal_idx]
            room_match = rooms == goal_room if group == 'short' else rooms != goal_room
            if group == 'short' and goal_room != row['start_room']:
                continue
            possible = np.flatnonzero(room_match & (arc[g] - arc[anchors] >= MIN_SURVEY_TRAVEL[group]))
            if not len(possible):
                continue
            s, start_room, start, sp = pool[rng.choice(possible)]
            counts[band] += 1
            return dict(id=row['id'], split=row['split'], group=group, survey_start=origin,
                        survey=row['survey'], start_room=start_room, goal_room=goal_room,
                        start=start, goal=goal, start_anchor=s, goal_anchor=g,
                        survey_length_m=round(float(arc[-1]), 5),
                        start_progress=round(float(arc[s] / arc[-1]), 5),
                        goal_progress=round(float(arc[g] / arc[-1]), 5),
                        along_survey_m=round(float(arc[g] - arc[s]), 5),
                        geodesic_m=round(geodesic(env, sp, gp), 5),
                        straight_line_m=round(float(np.linalg.norm(sp - gp)), 5))
    raise ValueError(f"No feasible directed pair on {row['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=MANIFEST)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=8803)
    args = parser.parse_args()
    original = json.loads(args.source.read_text())
    folder = ROOT / 'data/mp3d_example'
    scene = folder / original['scene'] / (original['scene'] + '.glb')
    regions = floor_regions(scene.with_suffix('.house'))
    env = HabitatRoom(scene, original['floor_height'], folder / 'mp3d.scene_dataset_config.json')
    rng = np.random.default_rng(args.seed)
    counts = defaultdict(lambda: [0, 0, 0])
    try:
        rows = [resample_episode(env, row, regions, counts[row['split'], row['group']], rng)
                for row in original['episodes']]
    finally:
        env.close()
    header = dict(scene=original['scene'], floor_height=original['floor_height'], seed=args.seed,
                  min_along_survey_m=MIN_SURVEY_TRAVEL)
    body = ',\n'.join('    ' + json.dumps(row, allow_nan=False) for row in rows)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(header, indent=2)[:-2] + ',\n  "episodes": [\n' + body + '\n  ]\n}\n')
    print(f'Wrote {len(rows)} pairs; goal counts by survey third: {dict(counts)}')


if __name__ == '__main__':
    main()
