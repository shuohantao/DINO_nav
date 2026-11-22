"""Checks for closed_loop.py. They need no simulator and no model weights.

Run all:        bash run_wsl.sh -m unittest -v test_closed_loop
Run one piece:  bash run_wsl.sh -m unittest -v test_closed_loop.Piece2Measurement
"""
import math
import unittest

import numpy as np

from closed_loop_estimation import (ACTION_STEP, alignment_cost, candidate_grid, compose, dead_reckon, expected_view_pose,
                         guess_cost, inverse, relative, search)
from navigation import ACTIONS, TURN, LocalMap, feature_loss, motion, normalize, rotation


def wrap(pose):
    """The same pose with yaw between -180 and 180 degrees, so equal poses compare equal."""
    return np.array([pose[0], pose[1], math.remainder(pose[2], 2 * math.pi)])


def to_camera(points, pose):
    """3D points as seen from a camera at pose: the expression LocalMap.visible_patches uses."""
    return (points - [pose[0], 0, pose[1]]) @ rotation(pose[2])


class ToyWorld:
    """A rectangular room with a smooth pattern on every surface, seen through the repo's camera model."""

    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)
        self.lo, self.hi = np.array([-4.0, -3.0]), np.array([4.0, 7.0])   # the four walls, in map x and map z
        self.waves = rng.uniform(-1.5, 1.5, size=(12, 3))                 # how fast each feature changes per metre
        self.phase = rng.uniform(0, 2 * np.pi, size=12)
        v, u = np.mgrid[0:224, 0:224]
        self.xn, self.yn = (u + 0.5 - 112) / 112, (v + 0.5 - 112) / 112   # each pixel's ray in the camera's frame

    def look(self, pose):
        """What a camera at pose [x, z, yaw] on the map sees: (depth 224 x 224, patches 16 x 16 x 12)."""
        x, z, yaw = pose
        c, s = np.cos(yaw), np.sin(yaw)
        dx, dz = self.xn * c + s, -self.xn * s + c                        # ray directions on the map
        with np.errstate(divide='ignore', invalid='ignore'):
            tx = np.where(dx > 0, (self.hi[0] - x) / dx, np.where(dx < 0, (self.lo[0] - x) / dx, np.inf))
            tz = np.where(dz > 0, (self.hi[1] - z) / dz, np.where(dz < 0, (self.lo[1] - z) / dz, np.inf))
            ty = np.where(self.yn > 0, 1.2 / self.yn, np.where(self.yn < 0, -1.4 / self.yn, np.inf))   # floor, ceiling
        depth = np.minimum(np.minimum(tx, tz), ty)
        hit = np.stack([x + depth * dx, z + depth * dz, 1.2 - depth * self.yn], axis=-1)   # map x, map z, height
        pixels = np.sin(hit @ self.waves.T + self.phase)
        patches = pixels.reshape(16, 14, 16, 14, 12).mean(axis=(1, 3))
        return depth.astype(np.float32), normalize(patches).astype(np.float32)


class Piece1Geometry(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8803)
        self.poses = np.c_[rng.uniform(-3, 3, (20, 2)), rng.uniform(-math.pi, math.pi, 20)]
        self.points = np.c_[rng.uniform(-4, 4, 50), rng.uniform(-1, 1, 50), rng.uniform(-4, 4, 50)]

    def test_1_example_from_the_comments(self):
        a = np.array([1., 2., math.radians(90)])
        np.testing.assert_allclose(compose(a, np.array([0., .15, 0.])), [1.15, 2., math.radians(90)], atol=1e-12)

    def test_2_compose_with_an_action_step_is_motion(self):
        for pose in self.poses:
            for action in ACTIONS:
                np.testing.assert_allclose(compose(pose, ACTION_STEP[action]), motion(pose, action), atol=1e-12)

    def test_3_grouping_does_not_matter(self):
        a, b, c = self.poses[:3]
        np.testing.assert_allclose(compose(compose(a, b), c), compose(a, compose(b, c)), atol=1e-12)

    def test_4_inverse_is_the_way_back(self):
        for pose in self.poses:
            np.testing.assert_allclose(wrap(compose(pose, inverse(pose))), 0, atol=1e-12)
            np.testing.assert_allclose(wrap(compose(inverse(pose), pose)), 0, atol=1e-12)

    def test_5_relative_then_compose_returns_the_pose(self):
        for a, b in zip(self.poses[:10], self.poses[10:]):
            np.testing.assert_allclose(compose(a, relative(a, b)), b, atol=1e-12)

    def test_6_relative_is_the_pose_the_renderer_expects(self):
        # Points the robot sees, viewed again from relative(robot, node), must be what the node sees.
        for robot, node in zip(self.poses[:10], self.poses[10:]):
            seen_by_robot = to_camera(self.points, robot)
            np.testing.assert_allclose(to_camera(seen_by_robot, relative(robot, node)),
                                       to_camera(self.points, node), atol=1e-9)

    def test_7_dead_reckoning_follows_the_action_tape(self):
        tape = ['forward', 'right', 'forward', 'forward', 'left', 'left', 'forward']
        poses = dead_reckon(tape)
        self.assertEqual(poses.shape, (len(tape) + 1, 3))
        expected = np.zeros(3)
        for pose, action in zip(poses[1:], tape):
            expected = motion(expected, action)
            np.testing.assert_allclose(pose, expected, atol=1e-12)


class Piece2Measurement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A flat wall 3 m ahead with random patches, as in test_core.
        patches = normalize(np.random.default_rng(4).normal(size=(16, 16, 12))).astype(np.float32)
        cls.wall = LocalMap(np.full((224, 224), 3.0), patches)
        # A toy room, a survey through it, and a robot that stands off the survey near node 2.
        cls.world = ToyWorld()
        cls.nodes = dead_reckon(['forward'] * 12 + ['right'] * 3 + ['forward'] * 8)
        cls.truth = compose(cls.nodes[2], [0.25, -0.10, TURN])
        cls.view = LocalMap(*cls.world.look(cls.truth))
        cls.node = 6                                           # about 0.7 m ahead of the robot
        cls.stored = cls.world.look(cls.nodes[cls.node])[1]

    def test_1_alignment_cost_is_zero_where_the_view_was_taken(self):
        true_pose = np.array([0., .5, 0.])
        target, _ = self.wall.render(true_pose)
        self.assertAlmostEqual(alignment_cost(self.wall, target, true_pose), 0, places=6)
        self.assertGreater(alignment_cost(self.wall, target, [0., .5, 2 * TURN]), .5)

    def test_2_alignment_cost_is_render_then_loss(self):
        target, _ = self.wall.render(np.array([0., .5, 0.]))
        for xi in ([0, 0, 0], [0, 0, TURN], [.3, .2, -TURN], [0, -1, 0], [0, -4, 0]):
            predicted, mask = self.wall.render(np.array(xi, dtype=float))
            self.assertAlmostEqual(alignment_cost(self.wall, target, xi), feature_loss(predicted, target, mask), places=6)

    def test_3_expected_view_pose_examples(self):
        np.testing.assert_allclose(expected_view_pose([.3, .1, 0.], [0., .6, 0.]), [-.3, .5, 0.], atol=1e-12)
        turned = expected_view_pose([.3, .1, math.radians(90)], [0., .6, 0.])
        np.testing.assert_allclose(wrap(turned), [-.5, -.3, math.radians(-90)], atol=1e-12)

    def test_4_guess_cost_is_lowest_near_the_true_turn(self):
        def cost(offset):
            return guess_cost(self.view, compose(self.truth, offset), self.nodes[self.node], self.stored)
        self.assertLess(cost([0, 0, 0]), .2)
        for turn in (-2 * TURN, -TURN, TURN, 2 * TURN):
            self.assertGreater(cost([0, 0, turn]), cost([0, 0, 0]) + .1)

    def test_5_candidate_grid_holds_every_combination(self):
        center = np.array([1., 2., math.radians(90)])
        grid = candidate_grid(center, [-.1, 0., .1], [0., .2], [0., TURN])
        self.assertEqual(grid.shape, (12, 3))
        wanted = [compose(center, [dx, dz, dyaw]) for dx in (-.1, 0., .1) for dz in (0., .2) for dyaw in (0., TURN)]
        key = lambda poses: np.round(poses, 6)[np.lexsort(np.round(poses, 6).T)]
        np.testing.assert_allclose(key(grid), key(np.array(wanted)))
        # "0.1 m sideways" from a center that faces along map x moves the guess along map z.
        np.testing.assert_allclose(candidate_grid(center, [.1], [0.], [0.])[0], [1., 1.9, math.radians(90)], atol=1e-12)

    def test_6_search_returns_the_lowest_cost_candidate(self):
        few = np.array([compose(self.nodes[2], offset) for offset in
                        ([0, 0, 0], [.3, -.1, TURN], [-.3, .2, 0], [.2, 0, TURN], [0, 0, -TURN])])
        best, costs = search(self.view, self.nodes[self.node], self.stored, few)
        wanted = [guess_cost(self.view, guess, self.nodes[self.node], self.stored) for guess in few]
        np.testing.assert_allclose(costs, wanted, atol=1e-9)
        np.testing.assert_allclose(best, few[int(np.argmin(wanted))])

    def test_7_one_view_finds_the_turn_and_the_side_offset(self):
        # The robot only knows it is somewhere near node 2. One view pins the turn and the sideways
        # offset. The offset along the viewing direction is the weak one, which Piece 3 addresses.
        steps = np.round(np.arange(-.6, .601, .1), 2)
        candidates = candidate_grid(self.nodes[2], steps, steps, np.radians([-30, -15, 0, 15, 30]))
        best, costs = search(self.view, self.nodes[self.node], self.stored, candidates)
        miss = relative(self.truth, best)                      # the best guess as seen from the true pose
        self.assertEqual(len(costs), 845)
        self.assertAlmostEqual(math.remainder(miss[2], 2 * math.pi), 0, places=6)
        self.assertLessEqual(abs(miss[0]), .10)
        self.assertLessEqual(abs(miss[1]), .35)


if __name__ == '__main__':
    unittest.main()