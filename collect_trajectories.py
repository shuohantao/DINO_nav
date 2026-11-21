"""Collect one room-covering trajectory per Matterport3D scan, then sample
start/goal pairs around it at least --d-min apart by shortest navigable path.

Each trajectory is a fixed F/L/R action tape from a recorded start pose, like
the benchmark surveys, but there is one long tape per scan. It tours the most
open walkable point of every reachable annotated room and looks around in
place on arrival. Collection uses the navigation mesh as an oracle and does not
render. --check replays every tape with rendering and re-verifies each episode,
including that neither navigation image appears in the trajectory.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import zlib

from matplotlib.path import Path as Polygon
import numpy as np

from benchmark import ACTIONS, MAX_SURVEY_GAP, MIN_SURVEY_GAP, ROOT, geodesic, nearest_survey_anchor, survey_arclength
from navigation import STEP, TURN, HabitatRoom

KEYS = {name: key for key, name in ACTIONS.items()}
# Region codes from the Matterport3D house-file specification.
LABELS = {
    'a': 'bathroom', 'b': 'bedroom', 'c': 'closet', 'd': 'dining room', 'e': 'entryway/foyer/lobby',
    'f': 'familyroom', 'g': 'garage', 'h': 'hallway', 'i': 'library', 'j': 'laundryroom/mudroom',
    'k': 'kitchen', 'l': 'living room', 'm': 'meetingroom/conferenceroom', 'n': 'lounge', 'o': 'office',
    'p': 'porch/terrace/deck/driveway', 'r': 'rec/game', 's': 'stairs', 't': 'toilet',
    'u': 'utilityroom/toolroom', 'v': 'tv', 'w': 'workout/gym/exercise', 'x': 'outdoor', 'y': 'balcony',
    'z': 'other room', 'B': 'bar', 'C': 'classroom', 'D': 'dining booth', 'S': 'spa/sauna', 'Z': 'junk',
    '-': 'no label',
}
COORDINATES = ('Poses are [world_x, -world_z, yaw_radians, world_y]: the planar convention of '
               'configs/course_benchmark.json plus the navmesh height, which selects the floor. '
               'Other positions are Habitat world XYZ.')
GRID = 0.2              # m between floor samples when placing room waypoints
MIN_ROOM_AREA = 0.2     # m^2 of reachable floor needed to make a room a tour stop
CLEARANCE = 0.3         # m of open floor around a room stop beyond which more earns nothing
LEVEL_TOLERANCE = 1.0   # m between a navmesh point and its room's annotated floor
HEADING_TURNS = 2       # endpoint heading offset in 15 degree turns, as in resample_benchmark.py
ATTEMPTS = 500          # endpoint pairs drawn per episode before a scan is skipped


class SkipScan(Exception):
    pass


@dataclass
class Room:
    region: int
    level: int
    label: str
    floors: list = field(default_factory=list)  # (polygon in scan XY, floor height)

    def contains(self, points):
        """Membership of Habitat world points; scan XY is world (x, -z), scan Z is world y."""
        points = np.atleast_2d(points)
        inside = np.zeros(len(points), bool)
        for polygon, height in self.floors:
            level = np.abs(points[:, 1] - height) < LEVEL_TOLERANCE
            inside |= level & polygon.contains_points(np.c_[points[:, 0], -points[:, 2]])
        return inside


def read_rooms(house):
    regions, surfaces, corners = {}, {}, defaultdict(list)
    for line in Path(house).read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == 'R':
            regions[int(fields[1])] = int(fields[2]), fields[5]
        elif fields and fields[0] == 'S' and fields[4] == 'F':
            surfaces[fields[1]] = int(fields[2])
        elif fields and fields[0] == 'V' and fields[3] == 'F':
            corners[fields[2]].append([float(v) for v in fields[4:7]])
    rooms = {}
    for surface, points in corners.items():
        region = surfaces.get(surface)
        if region in regions and len(points) >= 3:
            points = np.array(points)
            room = rooms.setdefault(region, Room(region, *regions[region]))
            room.floors.append((Polygon(points[:, :2]), float(points[:, 2].mean())))
    return [rooms[region] for region in sorted(rooms)]


def room_at(rooms, point):
    return next((room for room in rooms if room.contains(point)[0]), None)


def edge_distance(polygon, xy):
    """Distance from a 2D point to the edges of a closed polygon."""
    a = polygon.vertices
    ab = np.roll(a, -1, axis=0) - a
    t = np.clip(((xy - a) * ab).sum(1) / np.maximum((ab**2).sum(1), 1e-12), 0, 1)
    return float(np.linalg.norm(xy - a - t[:, None] * ab, axis=1).min())


def room_waypoints(pathfinder, rooms):
    """Deepest open floor point of each room, on the navmesh island that reaches the most rooms."""
    samples = defaultdict(lambda: defaultdict(list))  # island -> region -> [(clearance, depth, point)]
    for room in rooms:
        for polygon, height in room.floors:
            lo, hi = polygon.vertices.min(0), polygon.vertices.max(0)
            x, y = np.meshgrid(np.arange(lo[0] + GRID / 2, hi[0], GRID), np.arange(lo[1] + GRID / 2, hi[1], GRID))
            grid = np.c_[x.ravel(), y.ravel()]
            for gx, gy in grid[polygon.contains_points(grid)]:
                point = np.array(pathfinder.snap_point(np.array([gx, height, -gy])), dtype=float)
                if (not np.isfinite(point).all() or math.hypot(point[0] - gx, point[2] + gy) > GRID / 2
                        or not room.contains(point)[0]):
                    continue
                clearance = pathfinder.distance_to_closest_obstacle(point, CLEARANCE)
                depth = edge_distance(polygon, np.array([point[0], -point[2]]))
                samples[pathfinder.get_island(point)][room.region].append((clearance, depth, point))
    if not samples:
        return {}

    def usable(island):
        return {region: rows for region, rows in samples[island].items() if len(rows) * GRID**2 >= MIN_ROOM_AREA}
    # Furniture tops form small islands, so area alone could select a bed.
    main = max(samples, key=lambda island: (len(usable(island)), pathfinder.island_area(island)))
    waypoints = {}
    for region, rows in usable(main).items():
        # Navmesh clearance stays high through doorways, so favour distance from the room outline,
        # discounted for points pressed against furniture or walls. Rooms are often cluttered.
        waypoints[region] = max(rows, key=lambda row: row[1] * min(1.0, row[0] / CLEARANCE))[2]
    return waypoints


def tour_order(distances):
    """Short open path through every stop: nearest neighbour from each start, then 2-opt."""
    n = len(distances)

    def edge(a, b):
        return 0.0 if a is None or b is None else distances[a, b]

    def length(order):
        return sum(distances[a, b] for a, b in zip(order, order[1:]))
    best = None
    for first in range(n):
        order, left = [first], set(range(n)) - {first}
        while left:
            order.append(min(sorted(left), key=lambda j: distances[order[-1], j]))
            left.remove(order[-1])
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                for j in range(i + 2, n + 1):
                    a, b, c, d = order[i - 1] if i else None, order[i], order[j - 1], order[j] if j < n else None
                    if edge(a, c) + edge(b, d) < edge(a, b) + edge(c, d) - 1e-9:
                        order[i:j] = order[i:j][::-1]
                        improved = True
        if best is None or length(order) < length(best) - 1e-9:
            best = order
    return best


def initial_yaw(env, start, target):
    path = env.hs.ShortestPath()
    path.requested_start, path.requested_end = start, target
    if env.sim.pathfinder.find_path(path):
        for point in path.points[1:]:
            dx, _, dz = np.asarray(point) - start
            if math.hypot(dx, dz) > 1e-3:
                return math.atan2(dx, -dz)
    return 0.0


def drive(env, waypoints, args):
    """Follow geodesics between room stops, turning in place on arrival. Agent motion only, no rendering."""
    from habitat_sim.errors import GreedyFollowerError
    from habitat_sim.nav import GreedyGeodesicFollower

    first = waypoints[0]
    yaw = initial_yaw(env, first, waypoints[1]) if len(waypoints) > 1 else 0.0
    start = [round(float(first[0]), 6), round(float(-first[2]), 6), round(yaw, 9), round(float(first[1]), 6)]
    env.reset(start)
    actions, positions, headings, reached = [], [env.position()], [env.heading()], []

    def act(name):
        env.agent.act(name)
        actions.append(KEYS[name])
        positions.append(env.position())
        headings.append(env.heading())

    for goal in waypoints:
        follower = GreedyGeodesicFollower(env.sim.pathfinder, env.agent, goal_radius=args.waypoint_radius,
                                          forward_key='forward', left_key='left', right_key='right', stop_key=None)
        distance = geodesic(env, np.array(positions[-1]), goal)
        limit = min(args.max_steps, len(actions) + 3 * math.ceil(distance / STEP) + 100) if math.isfinite(distance) else 0
        arrived = False
        while len(actions) < limit:
            try:
                name = follower.next_action_along(goal)
            except GreedyFollowerError:
                break
            if name is None:
                arrived = True
                break
            act(name)
        for _ in range(min(args.look_around_turns, args.max_steps - len(actions)) if arrived else 0):
            act('right')
        reached.append(arrived)
        if len(actions) >= args.max_steps:
            print(f'  stopped at --max-steps {args.max_steps}', flush=True)
            break
    reached += [False] * (len(waypoints) - len(reached))
    return start, ''.join(actions), np.array(positions), np.array(headings), reached


def sample_endpoint(env, positions, headings, moving, rooms, args, rng):
    """Offset a random trajectory waypoint; walkable distance to the whole trajectory stays in the gap bounds."""
    pathfinder = env.sim.pathfinder
    for _ in range(200):
        waypoint = positions[rng.choice(moving)]
        radius = math.sqrt(rng.uniform(args.gap_min**2, args.gap_max**2))
        angle = rng.uniform(-math.pi, math.pi)
        x = round(float(waypoint[0] + radius * math.cos(angle)), 6)
        minus_z = round(float(-waypoint[2] - radius * math.sin(angle)), 6)
        height = round(float(waypoint[1]), 6)
        # Same expression as HabitatRoom.reset, so the stored pose reproduces this point.
        point = np.array(pathfinder.snap_point(np.array([x, height, -minus_z])), dtype=float)
        if (not np.isfinite(point).all() or math.hypot(point[0] - x, point[2] + minus_z) > .025
                or abs(point[1] - height) > .25):
            continue
        room = room_at(rooms, point)
        if room is None:
            continue
        anchor, gap = nearest_survey_anchor(env, positions, point)
        if anchor is None or not args.gap_min <= gap <= args.gap_max:
            continue
        yaw = math.remainder(headings[anchor] + int(rng.integers(-HEADING_TURNS, HEADING_TURNS + 1)) * TURN, 2 * math.pi)
        return dict(pose=[x, minus_z, round(yaw, 9), height], point=point, anchor=anchor, gap=gap, room=room)
    raise SkipScan('could not place an endpoint near the trajectory')


def sample_pair(env, positions, headings, moving, rooms, args, rng):
    for _ in range(ATTEMPTS):
        a, b = (sample_endpoint(env, positions, headings, moving, rooms, args, rng) for _ in range(2))
        if args.directed:
            # The graph is a directed chain, so the start must precede the goal on the tape.
            if a['anchor'] == b['anchor']:
                continue
            if a['anchor'] > b['anchor']:
                a, b = b, a
        distance = geodesic(env, a['point'], b['point'])
        if math.isfinite(distance) and distance >= args.d_min:
            return a, b, distance
    raise SkipScan(f'no start/goal pair {args.d_min} m apart after {ATTEMPTS} draws')


def sample_episodes(env, scan, positions, headings, arc, rooms, args, rng):
    # Draw waypoints uniformly over places, not over in-place turns.
    moving = np.flatnonzero(np.r_[True, np.any(np.diff(positions, axis=0) != 0, axis=1)])
    episodes = []
    for index in range(args.episodes_per_scan):
        start, goal, distance = sample_pair(env, positions, headings, moving, rooms, args, rng)
        s, g = start['anchor'], goal['anchor']
        episodes.append(dict(
            id=f'{scan}-{index:03d}', start=start['pose'], goal=goal['pose'], start_anchor=s, goal_anchor=g,
            start_room=start['room'].region, goal_room=goal['room'].region,
            start_label=LABELS.get(start['room'].label, start['room'].label),
            goal_label=LABELS.get(goal['room'].label, goal['room'].label),
            start_gap_m=round(start['gap'], 5), goal_gap_m=round(goal['gap'], 5),
            geodesic_m=round(distance, 5), straight_line_m=round(float(np.linalg.norm(start['point'] - goal['point'])), 5),
            along_trajectory_m=round(float(abs(arc[g] - arc[s])), 5),
            start_progress=round(float(arc[s] / arc[-1]), 5), goal_progress=round(float(arc[g] / arc[-1]), 5),
        ))
    return episodes


def open_scan(args, scan):
    return HabitatRoom(args.data_dir / scan / f'{scan}.glb', 0.0, args.dataset_config)


def collect_scan(args, scan):
    house = args.data_dir / scan / f'{scan}.house'
    if not house.is_file():
        raise SkipScan('missing .house room annotations')
    rooms = read_rooms(house)
    targets = [room for room in rooms if room.label not in args.exclude_labels]
    env = open_scan(args, scan)
    try:
        waypoints = room_waypoints(env.sim.pathfinder, targets)
        if not waypoints:
            raise SkipScan('no reachable room floor')
        regions = list(waypoints)
        points = [waypoints[region] for region in regions]
        distances = np.array([[geodesic(env, a, b) if a is not b else 0.0 for b in points] for a in points])
        distances = np.where(np.isfinite(distances), distances, 1e6)
        order = [regions[i] for i in tour_order((distances + distances.T) / 2)]
        start, actions, positions, headings, reached = drive(env, [waypoints[r] for r in order], args)
        arc = survey_arclength(env, positions)
        rng = np.random.default_rng([args.seed, zlib.crc32(scan.encode())])
        episodes = sample_episodes(env, scan, positions, headings, arc, targets, args, rng)
    finally:
        env.close()

    rows = []
    for room in rooms:
        row = dict(region=room.region, label=LABELS.get(room.label, room.label), level=room.level)
        if room.label in args.exclude_labels:
            row['status'] = 'excluded'
        elif room.region not in waypoints:
            row['status'] = 'unreachable'
        else:
            k = order.index(room.region)
            row.update(status='covered' if room.contains(positions).any() else 'missed', tour_index=k,
                       waypoint=[round(float(v), 5) for v in waypoints[room.region]], waypoint_reached=reached[k])
        rows.append(row)
    status = [row['status'] for row in rows if row['status'] != 'excluded']
    summary = dict(rooms=len(status), covered=status.count('covered'), missed=status.count('missed'),
                   unreachable=status.count('unreachable'), steps=len(actions),
                   length_m=round(float(arc[-1]), 3), episodes=len(episodes))
    trajectory = dict(start=start, actions=actions, steps=len(actions), length_m=round(float(arc[-1]), 5),
                      end_position=[round(float(v), 6) for v in positions[-1]])
    return dict(scan=scan, coordinates=COORDINATES, coverage=summary, trajectory=trajectory), rows, episodes


def dump(path, header, **lists):
    """Readable JSON with one room or episode per line, as in configs/course_benchmark.json."""
    text = json.dumps(header, indent=2, allow_nan=False)[:-2]
    for key, items in lists.items():
        body = ',\n'.join('    ' + json.dumps(item, allow_nan=False) for item in items)
        text += f',\n  "{key}": [\n{body}\n  ]'
    with path.open('x', encoding='utf-8') as stream:
        stream.write(text + '\n}\n')


def available_scans(data_dir):
    return sorted(p.parent.name for p in data_dir.glob('*/*.glb') if p.stem == p.parent.name)


def collect(args):
    found = available_scans(args.data_dir)
    candidates = args.scans or found
    missing = sorted(set(candidates) - set(found))
    if missing:
        raise SystemExit(f'Scans not found under {args.data_dir}: {missing}')
    wanted = len(candidates) if args.num_scans is None else args.num_scans
    if wanted > len(candidates):
        raise SystemExit(f'--num-scans {wanted} requested, but only {len(candidates)} scans are available')
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f'{args.output} is not empty. Choose a fresh --output directory.')
    args.output.mkdir(parents=True, exist_ok=True)
    collected, skipped, coverage = [], {}, {}
    # Skipped scans are replaced by the next candidate until --num-scans succeed.
    for scan in candidates:
        if len(collected) == wanted:
            break
        print(f'{scan}: collecting', flush=True)
        try:
            header, rooms, episodes = collect_scan(args, scan)
        except SkipScan as reason:
            print(f'{scan}: skipped, {reason}', flush=True)
            skipped[scan] = str(reason)
            continue
        dump(args.output / f'{scan}.json', header, rooms=rooms, episodes=episodes)
        collected.append(scan)
        coverage[scan] = c = header['coverage']
        print(f"{scan}: {c['covered']}/{c['rooms']} rooms covered ({c['unreachable']} unreachable), "
              f"{c['steps']} actions, {c['length_m']:.1f} m, {c['episodes']} episodes", flush=True)
    settings = dict(seed=args.seed, episodes_per_scan=args.episodes_per_scan, d_min_m=args.d_min,
                    gap_min_m=args.gap_min, gap_max_m=args.gap_max, heading_offset_turns=HEADING_TURNS,
                    directed=args.directed, look_around_turns=args.look_around_turns,
                    waypoint_radius_m=args.waypoint_radius, max_steps=args.max_steps,
                    exclude_labels=sorted(args.exclude_labels))
    manifest = dict(description=__doc__.split('\n\n')[0].replace('\n', ' '), coordinates=COORDINATES,
                    settings=settings, scans=collected, skipped=skipped, coverage=coverage)
    with (args.output / 'manifest.json').open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(manifest, indent=2) + '\n')
    print(f'Wrote {len(collected)} scans and {sum(c["episodes"] for c in coverage.values())} episodes to {args.output}')
    if len(collected) < wanted:
        raise SystemExit(f'Only {len(collected)} of {wanted} requested scans succeeded')


def digest(rgb):
    return hashlib.sha1(np.ascontiguousarray(rgb).tobytes()).digest()


def check(args):
    """Replay each tape with rendering and re-verify every stored quantity."""
    manifest = json.loads((args.check / 'manifest.json').read_text())
    settings = manifest['settings']
    for scan in manifest['scans']:
        record = json.loads((args.check / f'{scan}.json').read_text())
        trajectory = record['trajectory']
        env = open_scan(args, scan)
        try:
            rgb, _ = env.reset(trajectory['start'])
            frames, positions = {digest(rgb)}, [env.position()]
            for key in trajectory['actions']:
                rgb, _ = env.step(ACTIONS[key])
                frames.add(digest(rgb))
                positions.append(env.position())
            positions = np.array(positions)
            arc = survey_arclength(env, positions)
            if (np.abs(positions[-1] - trajectory['end_position']).max() > 1e-5
                    or abs(arc[-1] - trajectory['length_m']) > .001):
                raise ValueError(f'{scan}: trajectory replay diverged from the recorded tape')
            for episode in record['episodes']:
                goal_rgb, _ = env.reset(episode['goal'])
                goal = np.array(env.position())
                start_rgb, _ = env.reset(episode['start'])
                start = np.array(env.position())
                name = episode['id']
                if digest(goal_rgb) in frames or digest(start_rgb) in frames:
                    raise ValueError(f'{name}: navigation start or goal image appears in the trajectory')
                distance = geodesic(env, start, goal)
                if abs(distance - episode['geodesic_m']) > .001 or distance < settings['d_min_m']:
                    raise ValueError(f'{name}: geodesic {distance:.3f} m is wrong or below d_min')
                for role, point in [('start', start), ('goal', goal)]:
                    anchor, gap = nearest_survey_anchor(env, positions, point)
                    if (anchor != episode[role + '_anchor']
                            or not settings['gap_min_m'] - 1e-6 <= gap <= settings['gap_max_m'] + 1e-6):
                        raise ValueError(f'{name}: {role} outside the trajectory offset bounds')
                if settings['directed'] and not episode['start_anchor'] < episode['goal_anchor']:
                    raise ValueError(f'{name}: start does not precede the goal on the directed trajectory')
                along = abs(arc[episode['goal_anchor']] - arc[episode['start_anchor']])
                if abs(along - episode['along_trajectory_m']) > .001:
                    raise ValueError(f'{name}: along-trajectory distance mismatch')
        finally:
            env.close()
        distances = [episode['geodesic_m'] for episode in record['episodes']]
        print(f"{scan}: replayed {trajectory['steps']} actions; {len(distances)} episodes verified, "
              f"geodesic {min(distances):.2f}-{max(distances):.2f} m", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path, help='Fresh directory for per-scan JSON files and manifest.json')
    mode.add_argument('--check', type=Path, metavar='DIR', help='Verify a collected directory instead')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/mp3d_example',
                        help='Folder of <scan>/<scan>.glb (default: the public example scan)')
    parser.add_argument('--dataset-config', type=Path,
                        help='Default: <data-dir>/mp3d.scene_dataset_config.json')
    parser.add_argument('--num-scans', type=int, help='Number of scans to collect (default: all found)')
    parser.add_argument('--scans', nargs='+', help='Candidate scan IDs, in order (default: all, sorted)')
    parser.add_argument('--episodes-per-scan', type=int, default=50)
    parser.add_argument('--d-min', type=float, default=3.0, help='Minimum start-goal geodesic distance in m')
    parser.add_argument('--gap-min', type=float, default=MIN_SURVEY_GAP, help='Min endpoint offset from trajectory')
    parser.add_argument('--gap-max', type=float, default=MAX_SURVEY_GAP, help='Max endpoint offset from trajectory')
    parser.add_argument('--undirected', dest='directed', action='store_false',
                        help='Allow the goal to precede the start on the trajectory')
    parser.add_argument('--seed', type=int, default=8803)
    parser.add_argument('--look-around-turns', type=int, default=round(2 * math.pi / TURN) - 1,
                        help='Right turns on reaching each room (default: a full view, 23)')
    parser.add_argument('--waypoint-radius', type=float, default=0.25, help='Arrival radius at room stops in m')
    parser.add_argument('--max-steps', type=int, default=10000, help='Action cap per trajectory')
    parser.add_argument('--exclude-labels', nargs='*', default=['s', 'x', 'Z'],
                        help='MP3D region codes left out of the tour and endpoints (default: stairs, outdoor, junk)')
    args = parser.parse_args()
    args.dataset_config = args.dataset_config or args.data_dir / 'mp3d.scene_dataset_config.json'
    if not args.dataset_config.is_file():
        parser.error(f'{args.dataset_config} is missing. Copy data/mp3d_example/mp3d.scene_dataset_config.json '
                     'to the folder that holds the scan directories.')
    if args.num_scans is not None and args.num_scans < 1 or args.episodes_per_scan < 1:
        parser.error('--num-scans and --episodes-per-scan must be positive')
    if not 0 < args.gap_min <= args.gap_max:
        parser.error('Require 0 < --gap-min <= --gap-max; a zero gap would put endpoint images in the trajectory')
    if args.d_min < 0 or args.max_steps < 1 or args.look_around_turns < 0:
        parser.error('--d-min, --max-steps and --look-around-turns must be non-negative')
    args.exclude_labels = set(args.exclude_labels)
    return args


def main():
    args = parse_args()
    if args.check:
        check(args)
    else:
        collect(args)


if __name__ == '__main__':
    main()
