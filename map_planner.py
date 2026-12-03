"""map_planner: a map-based planner running on a SLAM map, the classical comparison the course guideline
suggests for goal-image navigation.

Mapping. Every tour frame the graph methods use is also placed in a metric map. Like the graph, the map
gets only the tour's frames and recorded actions: each frame's pose comes from odometry along the recorded
actions, and the height change of forward steps (stairs) is measured by PnP against the previous frames.
Depth points near a frame's floor become walkable surface cells and the others become obstacle points, so
floors at different heights (and the stairs between them) stay apart. Each frame also keeps its SIFT
features with their 3D map points.

Localization. An image is placed in the map by retrieving map frames with a bag of SIFT words built from the
tour (as RGB-D SLAM systems relocalize), matching SIFT features to them and solving PnP with RANSAC. The
method uses no DINO features.

Planning. Dijkstra over the walkable cells, with obstacles inflated by the robot radius, gives each cell's
path to the goal. The robot follows that path with forward and turn actions, tracks its pose by odometry
from its commands, and relocalizes against the map every few actions.
"""
import math
from time import perf_counter

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from navigation import STEP, TURN

CAMERA_HEIGHT = 1.2
FOCAL = 112.0                       # 224 px, 90 degree field of view
K = np.array([[FOCAL, 0, 111.5], [0, FOCAL, 111.5], [0, 0, 1]])  # OpenCV pixel centres are integers

CELL = .05                          # horizontal map resolution, m
LEVEL = .1                          # vertical resolution of surface heights, m
FLOOR_BAND = .08                    # points this close to a frame's floor height are floor
MAX_RANGE = 5.0                     # depth used for mapping, m
BODY = (.2, 1.5)                    # heights above a surface that block it (Habitat climbs 0.2 m steps)
RADIUS = .2                         # robot radius (Habitat navmesh agent), m
MARGIN = .4                         # cells closer than this to an obstacle cost more
NEAR_COST = 3.0
STEP_LEVELS = 2                     # neighbouring surface cells connect within this many LEVELs
AHEAD, BLOCK_RADIUS = .25, .15      # cells cut in front of a robot whose forward motion was blocked
BLOCKED = 1e4                       # edge cost into a cut cell

SIFT_FEATURES = 400
RATIO = .8                          # Lowe's ratio test
MIN_INLIERS = 20
CANDIDATES = 5
GLOBAL_RETRY = 15                   # further retrieved frames tried when the top CANDIDATES give no pose
MIN_SHARED = 100                    # map columns two frames must share to measure a height change
HEIGHT_DEADBAND = .005              # smaller measured height changes count as a flat floor
MAX_RISE = .3                       # largest height change of one forward step, m
VOCABULARY = 500                    # visual words for place recognition (bag of SIFT words)


def world_points(depth_values, u, v, pose):
    """Camera pixels (u right, v down, continuous coordinates with pixel centres at integers) with depth,
    seen from an agent at pose (x, y, z, heading), as Habitat world points."""
    x, y, z, heading = pose
    cx = (u - 111.5) * depth_values / FOCAL
    cy = (v - 111.5) * depth_values / FOCAL
    c, s = math.cos(heading), math.sin(heading)
    return np.stack([x + cx * c + depth_values * s, y + CAMERA_HEIGHT - cy, z + cx * s - depth_values * c], -1)


def forward(heading):
    """Unit (x, z) step of an agent facing heading (0 faces -z, positive turns right)."""
    return math.sin(heading), -math.cos(heading)


class SlamMap:
    """Walkable surface cells, obstacle points, and localization features from one tour."""

    def __init__(self):
        self.sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.poses, self.features = [], []
        self._floor, self._obstacles, self._walked, self._surface = [], [], [], None

    # ----- mapping -----
    def add(self, rgb, depth, action=None, start=None):
        """Add the next tour frame. The first frame is placed at start (x, floor y, z, heading), which only
        fixes the map's coordinate frame. Each later frame's pose follows from the previous one by odometry
        for the recorded action, as for the graph's edges. Actions say nothing about height, so a forward
        step's height change (stairs, ramps) is measured from the depth: the surfaces the previous frame saw
        must line up with the same surfaces seen now."""
        keypoints, sift = self.sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        pose = tuple(map(float, start)) if action is None else odometry(self.poses[-1], action)
        v, u = np.mgrid[1:224:3, 1:224:3]
        d = depth[v, u]
        valid = np.isfinite(d) & (d > .1) & (d < MAX_RANGE)
        points = world_points(d[valid], u[valid].astype(float), v[valid].astype(float), pose)
        surface = self.lowest(points)
        if action == 'forward' and self._surface is not None:
            rise = self.rise(self._surface, surface)
            pose = (pose[0], pose[1] + rise, pose[2], pose[3])
            points[:, 1] += rise
            surface = surface[0], surface[1] + rise
        self._surface = surface
        self.poses.append(pose)
        height = points[:, 1] - pose[1]
        floor = np.abs(height) < FLOOR_BAND
        self._floor.append(np.unique(self.voxels(points[floor]), axis=0))
        self._obstacles.append(np.unique(self.voxels(points[~floor], vertical=CELL), axis=0))
        # The floor under and around the robot is out of view but was walked on.
        ring = np.stack(np.meshgrid(np.arange(-.15, .16, CELL), np.arange(-.15, .16, CELL)), -1).reshape(-1, 2)
        here = np.c_[pose[0] + ring[:, 0], np.full(len(ring), pose[1]), pose[2] + ring[:, 1]]
        self._floor.append(self.voxels(here))
        self._walked.append(self.voxels(here[np.hypot(ring[:, 0], ring[:, 1]) <= .1]))
        self.features.append(self.frame_features(keypoints, sift, depth, pose))
        if len(self._obstacles) % 200 == 0:
            self._floor = [np.unique(np.concatenate(self._floor), axis=0)]
            self._obstacles = [np.unique(np.concatenate(self._obstacles), axis=0)]

    @staticmethod
    def lowest(points):
        """Each map column a frame sees (CELL x CELL), with the height of its lowest point: (keys, heights)."""
        key = (np.floor(points[:, 0] / CELL).astype(np.int64) << 32) + np.floor(points[:, 2] / CELL).astype(np.int64)
        order = np.lexsort((points[:, 1], key))
        keys, first = np.unique(key[order], return_index=True)
        return keys, points[order[first], 1]

    @staticmethod
    def rise(before, after):
        """Height change between two frames: the median offset of the columns both saw, or 0 if they share
        too few or it is within the noise."""
        _, i, j = np.intersect1d(before[0], after[0], assume_unique=True, return_indices=True)
        if len(i) < MIN_SHARED:
            return 0.
        rise = float(np.median(before[1][i] - after[1][j]))
        return float(np.clip(rise, -MAX_RISE, MAX_RISE)) if abs(rise) >= HEIGHT_DEADBAND else 0.

    @staticmethod
    def voxels(points, vertical=LEVEL):
        return np.c_[np.floor(points[:, 0] / CELL), np.round(points[:, 1] / vertical),
                     np.floor(points[:, 2] / CELL)].astype(np.int32)

    @staticmethod
    def frame_features(keypoints, descriptors, depth, pose):
        """A map frame's SIFT features that have reliable depth, with their 3D map points."""
        if descriptors is None:
            return np.zeros((0, 128), np.uint8), np.zeros((0, 3), np.float32)
        pts = np.array([k.pt for k in keypoints])
        u, v = np.clip(np.round(pts).astype(int), 1, 222).T
        patch = np.stack([depth[v + dv, u + du] for dv in (-1, 0, 1) for du in (-1, 0, 1)])
        d = depth[v, u]
        # Corners on depth edges take the depth of either side; leave them out.
        good = np.isfinite(patch).all(0) & (d > .1) & (d < 8) & (patch.max(0) - patch.min(0) < .05 * d + .02)
        points = world_points(d[good], pts[good, 0], pts[good, 1], pose)
        return descriptors[good].astype(np.uint8), points.astype(np.float32)

    def finalize(self):
        """Build the place-recognition vocabulary and the walkable-cell graph once the tour is mapped."""
        self.poses = np.array(self.poses)
        self.build_vocabulary()
        surfaces = np.unique(np.concatenate(self._floor), axis=0)
        obstacles = np.unique(np.concatenate(self._obstacles), axis=0)
        walked = np.unique(np.concatenate(self._walked), axis=0)
        del self._floor, self._obstacles, self._walked
        # Cell centres in metres: x, surface height, z.
        sx, sy, sz = (surfaces[:, 0] + .5) * CELL, surfaces[:, 1] * LEVEL, (surfaces[:, 2] + .5) * CELL
        obstacles = obstacles[np.argsort(obstacles[:, 1], kind='stable')]
        oy = obstacles[:, 1] * CELL
        # Clearance of each surface cell: the horizontal distance to the nearest obstacle point in the BODY
        # height band above it, from one distance transform per surface height.
        clearance = np.empty(len(surfaces))
        pad = int(MARGIN / CELL) + 2
        for level in np.unique(surfaces[:, 1]):
            mine = np.flatnonzero(surfaces[:, 1] == level)
            low, high = surfaces[mine][:, [0, 2]].min(0) - pad, surfaces[mine][:, [0, 2]].max(0) + pad
            first = np.searchsorted(oy, level * LEVEL + BODY[0], 'left')
            last = np.searchsorted(oy, level * LEVEL + BODY[1], 'right')
            band = obstacles[first:last][:, [0, 2]]
            band = band[((band >= low) & (band <= high)).all(1)] - low
            free = np.ones(high - low + 1, bool)
            free[band[:, 0], band[:, 1]] = False
            distance = distance_transform_edt(free) * CELL
            clearance[mine] = distance[surfaces[mine, 0] - low[0], surfaces[mine, 2] - low[1]]
        self.all_surfaces, self.all_clearance = surfaces, clearance   # for diagnostics
        # Cells the robot walked through during the tour are walkable even where the depth shows less
        # clearance than the robot radius (the measured clearance is quantized to the map cells).
        on_tour = np.isin(self.encode(surfaces), self.encode(walked))
        keep = (clearance >= RADIUS) | on_tour
        self.cells = np.c_[sx, sy, sz][keep]
        self.keys = surfaces[keep]
        self.clearance = clearance[keep]
        cost = 1 + (NEAR_COST - 1) * np.clip((MARGIN - self.clearance) / (MARGIN - RADIUS), 0, 1)
        # Edges between neighbouring walkable cells whose heights differ by at most a step.
        order = np.lexsort((self.keys[:, 1], self.keys[:, 2], self.keys[:, 0]))
        self.cells, self.keys, self.clearance, cost = self.cells[order], self.keys[order], self.clearance[order], cost[order]
        code = self.encode(self.keys)
        rows, cols, weights = [], [], []
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dz == 0:
                    continue
                for dy in range(-STEP_LEVELS, STEP_LEVELS + 1):
                    target = self.encode(self.keys + [dx, dy, dz])
                    j = np.searchsorted(code, target)
                    j = np.minimum(j, len(code) - 1)
                    hit = code[j] == target
                    i = np.flatnonzero(hit)
                    rows.append(i)
                    cols.append(j[hit])
                    weights.append(math.hypot(dx, dz) * CELL * (cost[i] + cost[j[hit]]) / 2)
        n = len(self.cells)
        self.graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                                shape=(n, n)).tocsr()
        self.tree = cKDTree(np.c_[self.cells[:, 0], self.cells[:, 2], self.cells[:, 1] * 4])
        self.frame_tree = cKDTree(self.poses[:, [0, 2]])

    @staticmethod
    def encode(keys):
        k = keys.astype(np.int64) + [1 << 15, 1 << 10, 1 << 15]
        return (k[:, 0] << 37) | (k[:, 2] << 21) | k[:, 1]

    # ----- localization -----
    def build_vocabulary(self, sample=50000):
        """Bag-of-words place recognition: k-means visual words from the tour's SIFT features, and each
        frame's tf-idf word vector."""
        everything = np.concatenate([d for d, _ in self.features] + [np.zeros((0, 128))]).astype(np.float32)
        if len(everything) < VOCABULARY:   # too few features to learn words from
            everything = np.concatenate([everything, np.zeros((VOCABULARY, 128), np.float32)])
        rng = np.random.default_rng(0)
        picked = everything[rng.choice(len(everything), min(sample, len(everything)), replace=False)]
        cv2.setRNGSeed(0)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
        _, _, self.vocabulary = cv2.kmeans(picked, min(VOCABULARY, len(picked)), None, criteria, 1,
                                           cv2.KMEANS_PP_CENTERS)
        counts = np.stack([np.bincount(self.assign(d), minlength=len(self.vocabulary)) if len(d)
                           else np.zeros(len(self.vocabulary)) for d, _ in self.features])
        self.idf = np.log(len(counts) / (1 + (counts > 0).sum(0))).astype(np.float32)
        self.bow = np.stack([self.tfidf(c) for c in counts])

    def assign(self, descriptors):
        """Nearest visual word of each SIFT descriptor."""
        d = np.asarray(descriptors, np.float32)
        return np.argmax(d @ self.vocabulary.T - .5 * (self.vocabulary ** 2).sum(1), 1)

    def tfidf(self, counts):
        vector = counts / max(counts.sum(), 1) * self.idf
        return (vector / max(np.linalg.norm(vector), 1e-12)).astype(np.float32)

    def words(self, descriptors):
        """The tf-idf word vector of an image's SIFT descriptors."""
        if descriptors is None or not len(descriptors):
            return np.zeros(len(self.vocabulary), np.float32)
        return self.tfidf(np.bincount(self.assign(descriptors), minlength=len(self.vocabulary)))
    def localize(self, rgb, prior=None, radius=2.5):
        """Pose (x, floor y, z, heading) of the camera that took rgb. Without a prior, candidate map frames
        are retrieved by bag of SIFT words (the top CANDIDATES, then the next GLOBAL_RETRY if those give no
        pose), as RGB-D SLAM systems relocalize; with a prior pose, they are the frames that saw the same area
        from a similar heading, as a SLAM tracker would choose. Returns (pose or None, inliers, best candidate
        frame)."""
        keypoints, query = self.sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        if prior is not None:
            nearby = np.array(self.frame_tree.query_ball_point([prior[0], prior[2]], radius), int)
            nearby = nearby[np.abs(self.poses[nearby, 1] - prior[1]) < 1.0]
            if not len(nearby):
                return None, 0, None
            turn = np.abs(np.remainder(self.poses[nearby, 3] - prior[3] + math.pi, 2 * math.pi) - math.pi)
            offset = np.hypot(self.poses[nearby, 0] - prior[0], self.poses[nearby, 2] - prior[2])
            batches = [nearby[np.argsort(offset + turn)][:CANDIDATES]]
        else:
            ranked = np.argsort(-(self.bow @ self.words(query)))
            batches = [ranked[:CANDIDATES], ranked[CANDIDATES:CANDIDATES + GLOBAL_RETRY]]
        if query is None or len(keypoints) < 6:
            return None, 0, int(batches[0][0])
        best = None, 0, int(batches[0][0])
        for frames in batches:
            pose, inliers = self.solve(keypoints, query, frames)
            if pose is not None:
                return pose, inliers, int(frames[0])
            best = best if best[1] >= inliers else (None, inliers, best[2])
        return best

    def solve(self, keypoints, query, frames):
        """PnP of the query's SIFT features matched to the map points of frames: (pose or None, inliers)."""
        image_points = np.array([k.pt for k in keypoints])
        ranked = frames
        obj, img = [], []
        for frame in ranked:
            descriptors, points = self.features[frame]
            if len(descriptors) < 2:
                continue
            for pair in self.matcher.knnMatch(query, descriptors.astype(np.float32), k=2):
                if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance:
                    obj.append(points[pair[0].trainIdx])
                    img.append(image_points[pair[0].queryIdx])
        if len(obj) < MIN_INLIERS:
            return None, 0
        obj, img = np.array(obj, np.float64), np.array(img, np.float64)
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(obj, img, K, None, iterationsCount=500,
                                                     reprojectionError=3.0, confidence=.999,
                                                     flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers) < MIN_INLIERS:
            return None, 0 if inliers is None else len(inliers)
        inliers = inliers[:, 0]
        rvec, tvec = cv2.solvePnPRefineLM(obj[inliers], img[inliers], K, None, rvec, tvec)
        R = cv2.Rodrigues(rvec)[0]
        centre = -R.T @ tvec[:, 0]
        floor = centre[1] - CAMERA_HEIGHT
        # The camera is level and at camera height above some mapped floor.
        if R[1, 1] > -math.cos(math.radians(10)) or abs(floor - self.poses[int(ranked[0])][1]) > .5:
            return None, len(inliers)
        heading = math.atan2(R[2, 0], -R[2, 2])
        return (float(centre[0]), float(floor), float(centre[2]), heading), len(inliers)

    # ----- planning -----
    def nearest(self, pose):
        """Index of the walkable cell nearest a pose (x, floor y, z, ...)."""
        return int(self.tree.query([pose[0], pose[2], pose[1] * 4])[1])

    def plan(self, goal, graph=None):
        """Shortest paths from every walkable cell to the goal's cell: (cost, next cell toward the goal).
        graph is a trial's copy of the walkable graph with blocked cells cut, if any."""
        cost, toward = dijkstra(self.graph if graph is None else graph, indices=self.nearest(goal),
                                return_predecessors=True)
        return cost, toward

    def block(self, graph, pose):
        """Cut the walkable cells just ahead of a robot whose forward motion was blocked from graph (a
        trial's copy): moving into them costs BLOCKED per edge, so paths avoid them unless there is no other
        way. Returns the number of cells cut."""
        fx, fz = forward(pose[3])
        cells = self.tree.query_ball_point([pose[0] + AHEAD * fx, pose[2] + AHEAD * fz, pose[1] * 4], BLOCK_RADIUS)
        graph.data[np.isin(graph.indices, cells)] = BLOCKED
        return len(cells)

    def path_point(self, cell, plan, ahead):
        """The point `ahead` metres along the planned path from cell (the goal cell if nearer), and the path
        length walked to reach it; (None, inf) if cell cannot reach the goal."""
        cost, toward = plan
        if not np.isfinite(cost[cell]):
            return None, math.inf
        point, travelled = self.cells[cell], 0.
        while toward[cell] >= 0 and travelled < ahead:
            nxt = toward[cell]
            travelled += float(np.hypot(*(self.cells[nxt, [0, 2]] - self.cells[cell, [0, 2]])))
            cell, point = nxt, self.cells[nxt]
        return point, travelled


def robot_frame(point, pose):
    """(x right, z forward) of a world point (x, _, z) relative to an agent at pose (x, y, z, heading)."""
    dx, dz = point[0] - pose[0], point[2] - pose[2]
    c, s = math.cos(pose[3]), math.sin(pose[3])
    return dx * c + dz * s, dx * s - dz * c


def odometry(pose, action):
    """The pose after one commanded action, assuming it executed exactly."""
    x, y, z, heading = pose
    if action == 'forward':
        fx, fz = forward(heading)
        return x + STEP * fx, y, z + STEP * fz, heading
    turn = TURN if action == 'right' else -TURN
    return x, y, z, math.remainder(heading + turn, 2 * math.pi)


RELOCALIZE_EVERY = 3        # actions between relocalizations against the map
GOAL_ZONE = 1.0             # within this of the goal, the robot relocalizes after every action
LOOKAHEAD = .45             # m along the path that the robot steers toward
FINAL_RANGE = .6            # within this (and a short path) the robot drives to the goal pose itself
ARRIVE, HOLD = .15, 1.5     # arrival tolerance and hysteresis, as in graph_mpc_pose's approach
LOOK_TURNS = 24             # turns in place to find a start view that localizes
GATE_M, GATE_YAW = 1.0, math.radians(30)   # relocalizations must agree with odometry
BLOCKED_SHARE = .4          # moving less than this share of the commanded distance counts as blocked


def map_planner_trial(env, episode, graph, goal_features, goal_descriptor, goal_position, goal_heading,
                      encoder, local_budget, noise=None, slam=None, goal_rgb=None, oracle=False):
    """map_planner. With oracle, the same planner gets the true goal pose and the robot's true pose at every
    step (perfect localization), which bounds what a map-based planner on this map can reach."""
    import relative_pose as rp
    from benchmark import TrialObservations

    observations = TrialObservations(env, episode['id'], episode['start'], noise)
    rgb, depth = observations.rgb, observations.depth
    positions, actions, latencies = [env.position()], [], []
    stats = dict(goal_localized=None, start_localized=None, relocalized=0, look_actions=0, blocked=0)
    walkable = slam.graph.copy()   # this trial's map: cells where the robot was blocked get cut from it

    def truth():
        return (*map(float, env.position()), env.heading())

    # Evaluation protocol, not an input to the method: the action budget is the graph methods' budget for
    # this episode (the recorded route between their retrieved nodes plus the local budget), and the
    # retrieved nodes are reported as they are for the graph methods.
    _, descriptor = encoder(rgb)
    start_node, goal_node = graph.nearest(descriptor), graph.nearest(goal_descriptor)
    try:
        recorded = sum(len(edge) for _, edge in graph.route(start_node, goal_node))
    except ValueError:
        recorded = None
    budget = (recorded or 0) + local_budget
    began = perf_counter()
    # 1. Place the goal photo in the map, and plan from every cell to it.
    if oracle:
        goal = (*map(float, goal_position), goal_heading)
    else:
        goal, _, frame = slam.localize(goal_rgb)
        stats['goal_localized'] = goal is not None
        if goal is None:   # fall back on the pose of the map frame retrieved for it
            goal = tuple(map(float, slam.poses[frame]))
    plan = slam.plan(goal, walkable)
    graph_latency = (perf_counter() - began) * 1000

    def step(action):
        if len(actions) >= budget:
            return None
        actions.append(action)
        observation = observations.step(action)
        positions.append(env.position())
        return observation

    # 2. Place the robot in the map, turning in place until its view localizes.
    pose = frame = None
    for look in range(LOOK_TURNS + 1):
        t = perf_counter()
        if oracle:
            pose = truth()
        else:
            pose, _, frame = slam.localize(rgb)
        latencies.append((perf_counter() - t) * 1000)
        if pose is not None or look == LOOK_TURNS:
            break
        observation = step('right')
        if observation is None:
            break
        rgb, depth = observation
        stats['look_actions'] += 1
    if not oracle:
        stats['start_localized'] = pose is not None
        if pose is None:
            pose = tuple(map(float, slam.poses[frame]))
    if recorded is None:   # no recorded route: the planned path's length instead
        start_cost = plan[0][slam.nearest(pose)]
        budget += int(2 * start_cost / STEP) if np.isfinite(start_cost) else 0

    # 3. Follow the path, tracking the pose by odometry and relocalizing; then drive to the goal pose.
    termination, near, since, misses = 'budget', False, 0, 0
    fix, expected = pose, 0.   # the last localized pose, and the forward motion commanded since
    while len(actions) < budget:
        t = perf_counter()
        found = None
        if oracle:
            found = truth()
        elif since >= RELOCALIZE_EVERY or (since and math.hypot(goal[0] - pose[0], goal[2] - pose[2]) < GOAL_ZONE):
            since = 0
            found = slam.localize(rgb, prior=pose)[0]
            if found is None or not (math.hypot(found[0] - pose[0], found[2] - pose[2]) <= GATE_M and
                                     abs(math.remainder(found[3] - pose[3], 2 * math.pi)) <= GATE_YAW):
                misses += 1
                found = slam.localize(rgb)[0] if misses >= 3 else None   # lost: search the whole map
            if found is not None:
                misses = 0
                stats['relocalized'] += 1
        if found is not None:
            # Forward motion that the localized pose does not show was blocked: cut the cells ahead, replan.
            if expected >= STEP and math.hypot(found[0] - fix[0], found[2] - fix[2]) < BLOCKED_SHARE * expected:
                slam.block(walkable, found)
                plan = slam.plan(goal, walkable)
                stats['blocked'] += 1
            pose = fix = found
            expected = 0.
        cell = slam.nearest(pose)
        if not oracle:   # odometry has no height; follow the walkable surface (stairs)
            pose = (pose[0], float(slam.cells[cell, 1]), pose[2], pose[3])
        point, _ = slam.path_point(cell, plan, LOOKAHEAD)
        _, left = slam.path_point(cell, plan, 2 * FINAL_RANGE)
        straight = math.hypot(goal[0] - pose[0], goal[2] - pose[2])
        if point is None or (straight <= FINAL_RANGE and left < 2 * FINAL_RANGE):
            gx, gz = robot_frame(goal, pose)
            action, near = rp.decide((gx, gz, math.remainder(goal[3] - pose[3], 2 * math.pi)), ARRIVE, near, HOLD)
        else:
            near = False
            px, pz = robot_frame(point, pose)
            bearing = math.atan2(px, pz)
            action = ('right' if bearing > 0 else 'left') if abs(bearing) > rp.YAW_TOL else 'forward'
        if {action, actions[-1] if actions else None} == {'left', 'right'}:
            # Undoing the last turn: the direction lies between two 15 degree headings, within half a turn
            # of both. Drive on, or at the goal pose stop.
            action = None if near else 'forward'
        latencies.append((perf_counter() - t) * 1000)
        if action is None:
            if len(actions) < budget:
                actions.append('stop')
                termination = 'stop'
            break
        observation = step(action)
        if observation is None:
            break
        rgb, depth = observation
        pose = odometry(pose, action)
        expected += STEP if action == 'forward' else 0.
        since += 1

    position_error = float(np.linalg.norm(positions[-1] - goal_position))
    heading_error = abs(math.degrees(math.remainder(env.heading() - goal_heading, 2 * math.pi)))
    _, final_descriptor = encoder(observations.clean_rgb)
    success = termination == 'stop' and position_error <= .30 + 1e-6 and heading_error <= 15 + 1e-4
    return dict(method='map_planner_oracle' if oracle else 'map_planner', success=success,
                termination=termination, final_position_m=position_error,
                final_goal_dino_cosine_distance=1.0 - float(np.clip(final_descriptor @ goal_descriptor, -1, 1)),
                final_heading_deg=heading_error, actions=len(actions), motion_actions=len(positions) - 1,
                travel_m=float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
                start_node=start_node, goal_node=goal_node, graph_actions=0, recorded_route=recorded,
                # Evaluation only: how far the goal estimate was from the true goal.
                goal_estimate_m=float(math.hypot(goal[0] - goal_position[0], goal[2] - goal_position[2])),
                graph_plan_ms=graph_latency, **stats, local_plan_ms=latencies, action_trace=actions)
