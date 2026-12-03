"""Checks for map_planner: the camera model and PnP localization, the walkable-cell planner, and odometry."""
import math
import unittest

import cv2
import numpy as np

import map_planner as mp


def project(points, pose):
    """Pixels (u, v) and depth of world points seen from an agent at pose: the inverse of world_points."""
    x, y, z, heading = pose
    dx, dy, dz = points[:, 0] - x, points[:, 1] - y - mp.CAMERA_HEIGHT, points[:, 2] - z
    c, s = math.cos(heading), math.sin(heading)
    right, ahead = c * dx + s * dz, s * dx - c * dz
    return 111.5 + mp.FOCAL * right / ahead, 111.5 - mp.FOCAL * dy / ahead, ahead


def empty_map():
    slam = mp.SlamMap()
    slam.poses = [(0., 0., 0., 0.)]
    slam.features = [(np.zeros((0, 128), np.uint8), np.zeros((0, 3), np.float32))]
    return slam


class MapPlannerTests(unittest.TestCase):
    def test_world_points_invert_the_camera_projection(self):
        pose = (1.0, .2, -2.0, math.radians(35))
        rng = np.random.default_rng(0)
        u, v, d = rng.uniform(0, 223, 50), rng.uniform(0, 223, 50), rng.uniform(.5, 6, 50)
        points = mp.world_points(d, u, v, pose)
        pu, pv, pd = project(points, pose)
        np.testing.assert_allclose(np.c_[pu, pv, pd], np.c_[u, v, d], atol=1e-9)
        # Straight ahead at heading 0 is -z; positive heading turns right (+x).
        ahead = mp.world_points(np.array([2.]), np.array([111.5]), np.array([111.5]), (0, 0, 0, 0))[0]
        np.testing.assert_allclose(ahead, [0, mp.CAMERA_HEIGHT, -2], atol=1e-12)
        self.assertGreater(mp.forward(math.radians(30))[0], 0)

    def test_pnp_recovers_the_query_camera_pose(self):
        rng = np.random.default_rng(1)
        stored = (0., 0., 0., 0.)
        query = (.4, 0., -.3, math.radians(-20))
        points = mp.world_points(rng.uniform(1, 5, 300), rng.uniform(0, 223, 300), rng.uniform(0, 223, 300), stored)
        descriptors = rng.integers(0, 256, (300, 128)).astype(np.uint8)
        slam = empty_map()
        slam.poses = np.array([stored])
        slam.features = [(descriptors, points.astype(np.float32))]
        u, v, d = project(points, query)
        seen = (d > .1) & (u > 0) & (u < 223) & (v > 0) & (v < 223)
        keypoints = [cv2.KeyPoint(float(a), float(b), 3) for a, b in zip(u[seen], v[seen])]
        pose, inliers = slam.solve(keypoints, descriptors[seen].astype(np.float32), [0])
        self.assertGreaterEqual(inliers, mp.MIN_INLIERS)
        np.testing.assert_allclose(pose[:3], query[:3], atol=2e-3)
        self.assertAlmostEqual(math.remainder(pose[3] - query[3], 2 * math.pi), 0, delta=1e-3)

    def test_planner_goes_through_the_gap_and_replans_when_it_is_blocked(self):
        # A 4 m x 3 m floor split by a wall at x = 2 m with a 1 m gap at z in [1, 2] m.
        cells = np.stack(np.meshgrid(np.arange(80), np.arange(60), indexing='ij'), -1).reshape(-1, 2)
        floor = np.c_[cells[:, 0], np.zeros(len(cells), int), cells[:, 1]].astype(np.int32)
        wall = cells[(cells[:, 0] == 40) & ~((cells[:, 1] >= 20) & (cells[:, 1] < 40))]
        obstacles = np.concatenate([np.c_[wall[:, 0], np.full(len(wall), k), wall[:, 1]] for k in (10, 20)])
        slam = empty_map()
        slam._floor, slam._obstacles, slam._walked = [floor], [obstacles.astype(np.int32)], [floor[:0]]
        slam.finalize()
        self.assertGreaterEqual(slam.clearance.min(), mp.RADIUS)
        start, goal = (1.0, 0., .5, 0.), (3.0, 0., .5, 0.)
        plan = slam.plan(goal)
        cell, path = slam.nearest(start), []
        while plan[1][cell] >= 0:
            cell = plan[1][cell]
            path.append(slam.cells[cell])
        path = np.array(path)
        crossing = path[np.argmin(np.abs(path[:, 0] - 2.025))]
        self.assertTrue(1.0 < crossing[2] < 2.0, crossing)   # through the gap
        np.testing.assert_allclose(path[-1, [0, 2]], [3.0, .5], atol=.05)
        # Blocking the gap leaves only paths through cut cells, which cost at least BLOCKED.
        walkable = slam.graph.copy()
        for z in (1.25, 1.55, 1.85):   # a robot facing +x in front of the gap, blocked three times
            slam.block(walkable, (2.0 - mp.AHEAD, 0., z, math.pi / 2))
        self.assertGreater(slam.plan(goal, walkable)[0][slam.nearest(start)], mp.BLOCKED)

    def test_height_change_is_measured_from_the_surfaces_two_frames_share(self):
        rng = np.random.default_rng(2)
        floor = np.c_[rng.uniform(0, 3, 4000), np.zeros(4000), rng.uniform(0, 3, 4000)]
        table = np.c_[rng.uniform(1, 2, 500), np.full(500, .75), rng.uniform(1, 2, 500)]
        before = mp.SlamMap.lowest(np.concatenate([floor, table]))
        # The next frame, placed at the previous frame's height, sees the same surfaces 0.17 m too low.
        after = mp.SlamMap.lowest(np.concatenate([floor[1000:], table]) - [0, .17, 0])
        self.assertAlmostEqual(mp.SlamMap.rise(before, after), .17, places=6)
        self.assertEqual(mp.SlamMap.rise(before, mp.SlamMap.lowest(floor - [0, .001, 0])), 0.)   # flat floor

    def test_bag_of_words_retrieves_the_frame_with_the_same_features(self):
        rng = np.random.default_rng(3)
        slam = mp.SlamMap()
        slam.features = [(rng.integers(0, 256, (300, 128)).astype(np.uint8), np.zeros((300, 3), np.float32))
                         for _ in range(20)]
        slam.build_vocabulary()
        for k in (0, 7, 19):
            query = slam.features[k][0][rng.permutation(300)[:150]]
            self.assertEqual(int(np.argmax(slam.bow @ slam.words(query))), k)

    def test_odometry_follows_the_action_conventions(self):
        pose = mp.odometry((0., 0., 0., 0.), 'right')
        self.assertAlmostEqual(pose[3], mp.TURN)
        pose = mp.odometry(pose, 'forward')
        self.assertAlmostEqual(pose[0], mp.STEP * math.sin(mp.TURN))
        self.assertAlmostEqual(pose[2], -mp.STEP * math.cos(mp.TURN))
        x, z = mp.robot_frame((1., 0., 0.), (0., 0., 0., 0.))
        self.assertAlmostEqual(x, 1.)   # +x is to the right of an agent facing -z
        self.assertAlmostEqual(z, 0.)


if __name__ == '__main__':
    unittest.main()
