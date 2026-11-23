"""Checks for closed_loop_estimation.py. They need no simulator and no model weights.

Run all:        bash run_wsl.sh -m unittest -v test_closed_loop
Run one piece:  bash run_wsl.sh -m unittest -v test_closed_loop.Piece2Measurement
Check the lines added to benchmark.py:  bash run_wsl.sh -m unittest -v test_closed_loop.HookInBenchmark
"""
import math
import unittest

import numpy as np

import json

from closed_loop_estimation import (ACTION_STEP, CANNOT_COMPARE, Belief, ClosedLoopFollower, alignment_cost, arclength,
                                    bearing, belief_probabilities, candidate_grid, comparison_nodes, compose, dead_reckon,
                                    expected_view_pose, final_direction, guess_cost, inverse, lookahead_point, progress,
                                    reached_the_end, relative, search, steer, survey_around, to_probabilities,
                                    turn_between, update_log_belief)
from navigation import ACTIONS, STEP, TURN, Graph, LocalMap, feature_loss, motion, normalize, rotation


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


class ToyRobot:
    """Stands in for the simulator in benchmark.run_trial: it moves through a ToyWorld exactly as the actions say."""

    def __init__(self, world):
        self.world, self.pose = world, np.zeros(3)

    def observe(self):
        depth, patches = self.world.look(self.pose)
        return patches, depth                                   # the patch grid stands in for the camera image

    def reset(self, pose):
        self.pose = np.array(pose, dtype=float)
        return self.observe()

    def step(self, action):
        self.pose = compose(self.pose, ACTION_STEP[action])
        return self.observe()

    def position(self):
        return np.array([self.pose[0], 0.0, -self.pose[1]])    # the simulator's x, y, z: its z is minus the map's z

    def heading(self):
        return float(self.pose[2])


def toy_encoder(patches):
    """Stands in for DINO: the 'image' already is the patch grid, and the descriptor is its average."""
    return patches, normalize(patches.mean(axis=(0, 1)))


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

    def test_2_alignment_cost_is_the_feature_distance_on_the_covered_patches(self):
        target, _ = self.wall.render(np.array([0., .5, 0.]))
        for xi in ([0, 0, 0], [0, 0, TURN], [.3, .2, -TURN], [0, -1, 0]):
            predicted, mask = self.wall.render(np.array(xi, dtype=float))
            alike = np.sum(normalize(predicted[mask]) * normalize(target[mask]), axis=-1)
            cost = alignment_cost(self.wall, target, xi)
            self.assertAlmostEqual(cost, float(np.mean(1 - alike)), places=6)
            # The planner's loss adds 0.4 x the share of the picture that is not covered. The estimator's does not.
            self.assertAlmostEqual(feature_loss(predicted, target, mask) - cost, 0.4 * (1 - mask.mean()), places=6)
        # From 4 m further back the wall fills less than 35% of the picture: the two views cannot be compared.
        self.assertEqual(alignment_cost(self.wall, target, [0, -4, 0]), CANNOT_COMPARE)

    def test_3_expected_view_pose_examples(self):
        np.testing.assert_allclose(expected_view_pose([.3, .1, 0.], [0., .6, 0.]), [-.3, .5, 0.], atol=1e-12)
        turned = expected_view_pose([.3, .1, math.radians(90)], [0., .6, 0.])
        np.testing.assert_allclose(wrap(turned), [-.5, -.3, math.radians(-90)], atol=1e-12)

    def test_4_guess_cost_is_lowest_near_the_true_turn(self):
        def cost(offset):
            return guess_cost(self.view, compose(self.truth, offset), self.nodes[self.node], self.stored)
        self.assertLess(cost([0, 0, 0]), .1)
        for turn in (-2 * TURN, -TURN, TURN, 2 * TURN):
            self.assertGreater(cost([0, 0, turn]), cost([0, 0, 0]) + .25)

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
        # The robot only knows it is somewhere near node 2. One view pins the turn. Here it also gets the
        # sideways offset within 10 cm, but in this toy room one view says little about position: a guess
        # 0.2 m off changes the cost by at most 0.04, in either direction. (Real images say more: see the
        # table at the top of Piece 3 in closed_loop_estimation.py.)
        steps = np.round(np.arange(-.6, .601, .1), 2)
        candidates = candidate_grid(self.nodes[2], steps, steps, np.radians([-30, -15, 0, 15, 30]))
        best, costs = search(self.view, self.nodes[self.node], self.stored, candidates)
        miss = relative(self.truth, best)                      # the best guess as seen from the true pose
        self.assertEqual(len(costs), 845)
        self.assertAlmostEqual(math.remainder(miss[2], 2 * math.pi), 0, places=6)
        self.assertLessEqual(abs(miss[0]), .10)
        self.assertLessEqual(abs(miss[1]), .35)


class Piece3Estimator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The robot starts off the survey near node 2, looks, then turns left, walks three steps and looks again.
        cls.world = ToyWorld()
        cls.nodes = dead_reckon(['forward'] * 12 + ['right'] * 3 + ['forward'] * 8)
        cls.truth = compose(cls.nodes[2], [0.25, -0.10, TURN])
        steps = np.round(np.arange(-.6, .601, .1), 2)
        cls.candidates = candidate_grid(cls.nodes[2], steps, steps, np.radians([-30, -15, 0, 15, 30]))
        cls.costs = []
        for actions, node in (([], 10), (['left'] + ['forward'] * 3, 12)):       # the node about 1.2 m ahead each time
            moved = dead_reckon(actions)[-1]
            view = LocalMap(*cls.world.look(compose(cls.truth, moved)))
            stored = cls.world.look(cls.nodes[node])[1]
            cls.costs.append(np.array([guess_cost(view, compose(guess, moved), cls.nodes[node], stored)
                                       for guess in cls.candidates]))

    @staticmethod
    def needed_for_90_percent(probability):
        return int(np.searchsorted(np.cumsum(np.sort(probability)[::-1]), 0.9)) + 1

    def test_1_to_probabilities_is_a_softmax(self):
        pair = to_probabilities(np.array([0.10, 0.20]), 0.05)
        np.testing.assert_allclose(pair, [1 / (1 + math.exp(-2)), 1 - 1 / (1 + math.exp(-2))], atol=1e-12)
        np.testing.assert_allclose(to_probabilities(np.full(5, 10.0), 0.01), 0.2)      # no underflow to 0 / 0
        np.testing.assert_allclose(to_probabilities(self.costs[0], 0.05), to_probabilities(self.costs[0] + 7, 0.05))
        self.assertAlmostEqual(np.sum(to_probabilities(self.costs[0], 0.05)), 1.0, places=12)

    def test_2_one_update_is_bayes_rule(self):
        # Old belief 0.6 and 0.4, new weights 0.2 and 0.8: the new belief is 0.12 and 0.32, rescaled.
        before = np.log([0.6, 0.4])
        kept = before.copy()
        after = update_log_belief(before, -0.05 * np.log([0.2, 0.8]), 0.05)
        np.testing.assert_array_equal(before, kept)                                    # the input is left alone
        np.testing.assert_allclose(belief_probabilities(after), [0.12 / 0.44, 0.32 / 0.44], atol=1e-12)

    def test_3_belief_probabilities_survives_extreme_logs(self):
        np.testing.assert_allclose(belief_probabilities(np.full(4, -5000.0)), 0.25)
        np.testing.assert_allclose(belief_probabilities(np.array([0.0, -2000.0, -1.0])),
                                   [1 / (1 + math.exp(-1)), 0, 1 - 1 / (1 + math.exp(-1))], atol=1e-12)

    def test_4_two_views_add_their_costs_in_any_order(self):
        start = np.zeros(len(self.candidates))
        one_then_two = update_log_belief(update_log_belief(start, self.costs[0], 0.05), self.costs[1], 0.05)
        two_then_one = update_log_belief(update_log_belief(start, self.costs[1], 0.05), self.costs[0], 0.05)
        np.testing.assert_allclose(one_then_two, two_then_one, atol=1e-9)
        np.testing.assert_allclose(belief_probabilities(one_then_two),
                                   to_probabilities(self.costs[0] + self.costs[1], 0.05), atol=1e-12)

    def test_5_two_views_leave_fewer_plausible_starts_than_either_alone(self):
        start = np.zeros(len(self.candidates))
        alone = [belief_probabilities(update_log_belief(start, costs, 0.05)) for costs in self.costs]
        both = belief_probabilities(update_log_belief(update_log_belief(start, self.costs[0], 0.05), self.costs[1], 0.05))
        self.assertLess(self.needed_for_90_percent(both), 0.7 * min(self.needed_for_90_percent(p) for p in alone))
        miss = relative(self.truth, self.candidates[int(np.argmax(both))])
        self.assertAlmostEqual(math.remainder(miss[2], 2 * math.pi), 0, places=6)      # the turn is right
        self.assertLessEqual(math.hypot(miss[0], miss[1]), 0.15)


    def test_6_belief_moves_by_dead_reckoning_and_leaves_the_probabilities_alone(self):
        belief = Belief(self.candidates[:10], 0.05)
        actions = ['left', 'forward', 'forward', 'right', 'forward']
        for action in actions:
            belief.move(action)
        np.testing.assert_allclose(belief.moved, dead_reckon(actions)[-1], atol=1e-12)
        np.testing.assert_array_equal(belief.log_belief, np.zeros(10))

    def test_7_every_guess_gets_its_own_pose_now(self):
        belief = Belief(self.candidates[:10], 0.05)
        for action in ['right', 'right', 'forward']:
            belief.move(action)
        # Started on node 2 facing 30 degrees left: two right turns and a step put the robot 0.15 m up the survey.
        np.testing.assert_allclose(compose(compose(self.nodes[2], [0, 0, -2 * TURN]), belief.moved),
                                   [0.0, 0.45, 0.0], atol=1e-12)
        wanted = [compose(guess, belief.moved) for guess in self.candidates[:10]]
        np.testing.assert_allclose(belief.poses_now(), wanted, atol=1e-12)

    def test_8_the_belief_counts_a_look_as_the_rules_say(self):
        stored = [self.world.look(pose)[1] for pose in self.nodes]
        belief = Belief(self.candidates, 0.05)
        view = LocalMap(*self.world.look(self.truth))
        costs = belief.see(view, self.nodes, stored)
        # Rule 1: every guess is compared with its own node, the one comparison_nodes picks for it.
        chosen = comparison_nodes(self.candidates, self.nodes)
        np.testing.assert_array_equal(belief.nodes, chosen)
        wanted = np.array([guess_cost(view, guess, self.nodes[node], stored[node]) if node >= 0 else belief.nothing
                           for guess, node in zip(self.candidates, chosen)])
        np.testing.assert_allclose(costs, wanted, atol=1e-12)
        # Rule 2: the look counts, because some guess fits well.
        self.assertTrue(belief.confirmed)
        self.assertEqual(belief.looks, 1)
        self.assertLessEqual(belief.best_cost, belief.useful)
        # Rule 3: no guess does worse than "nothing to compare". After that it is Bayes' rule, as in test_2.
        worth = np.minimum(wanted, belief.nothing)
        self.assertAlmostEqual(belief.best_cost, worth.min())
        np.testing.assert_allclose(belief.probabilities(), to_probabilities(worth, 0.05), atol=1e-12)
        self.assertLessEqual(np.ptp(belief.log_belief), (belief.nothing - belief.best_cost) / 0.05 + 1e-9)
        # A second look after the robot has moved: the estimate of the pose NOW has the right heading.
        pose = self.truth
        for action in ['left'] + ['forward'] * 3:
            belief.move(action)
            pose = compose(pose, ACTION_STEP[action])
        belief.see(LocalMap(*self.world.look(pose)), self.nodes, stored)
        self.assertEqual(belief.looks, 2)
        miss = relative(pose, belief.pose_estimate())
        self.assertAlmostEqual(math.remainder(miss[2], 2 * math.pi), 0, places=6)
        self.assertLessEqual(math.hypot(miss[0], miss[1]), 0.25)
        np.testing.assert_allclose(belief.pose_estimate(), compose(belief.start_estimate(), belief.moved))
        self.assertEqual(belief.reference(), belief.nodes[int(np.argmax(belief.log_belief))])

    def test_9_arclength_and_progress(self):
        along = arclength(self.nodes)                                  # 12 forward, 3 right, 8 forward
        np.testing.assert_allclose(along[[0, 1, 12, 13, 15, 16, 23]], [0, 0.15, 1.8, 1.8, 1.8, 1.95, 3.0], atol=1e-9)
        self.assertEqual(progress(self.nodes, along, [0.2, 0.77, 0.0], previous=3), 5)  # the nearest node
        self.assertEqual(progress(self.nodes, along, [0.2, 0.77, 0.0], previous=8), 8)  # never back along the route
        self.assertEqual(progress(self.nodes, along, [0.6, 2.4, 0.8], previous=2), 6)   # at most 0.6 m further along

    def test_10_every_guess_is_compared_with_the_node_that_faces_its_way(self):
        corner = dead_reckon(['forward'] * 12 + ['right'] * 6 + ['forward'] * 8)
        # Nodes 0 to 12 run up the z axis facing 0 degrees. Nodes 12 to 18 turn on the spot at (0, 1.8), 15 degrees
        # at a time. Nodes 18 to 26 run along x facing 90 degrees, and the route ends at (1.2, 1.8).
        cases = [([0.0, 0.6, 0], 6, 'on the route: the node 0.3 m ahead'),
                 ([0.2, 0.6, 0], 6, '0.2 m beside the route: still the node 0.3 m ahead'),
                 ([0.0, 0.6, 7], 6, 'turned 7 degrees: nodes that face 0 still count as facing the same way'),
                 ([0.0, 1.8, 30], 14, 'on the corner, turned 30 degrees: the corner node that faces 30'),
                 ([0.0, 1.2, 30], 14, 'before the corner, turned 30: the far node that faces 30, not a near one that faces 0'),
                 ([0.0, 1.8, 20], 13, 'turned 20: the node that faces 15, not the one that faces 30'),
                 ([0.0, 0.6, 45], -1, 'turned 45: no node within 1 m faces within 37.5 degrees'),
                 ([1.2, 0.6, 0], -1, '1.2 m beside the route: no node within 1 m'),
                 ([1.5, 1.8, 90], 26, '0.3 m past the end: the last node, 0.3 m behind'),
                 ([1.8, 1.8, 90], -1, '0.6 m past the end: every node is more than 0.5 m behind')]
        guesses = np.array([[x, z, math.radians(degrees)] for (x, z, degrees), _, _ in cases])
        chosen = comparison_nodes(guesses, corner)
        for (_, wanted, why), node in zip(cases, chosen):
            self.assertEqual(node, wanted, msg=why)
        self.assertAlmostEqual(turn_between(math.radians(170), math.radians(-170)), math.radians(20))

    def test_11_a_look_counts_only_if_some_guess_fits(self):
        stored = [self.world.look(pose)[1] for pose in self.nodes]
        fits = LocalMap(*self.world.look(self.truth))
        # The robot faces the other way: nothing it sees is in any node's view.
        away = LocalMap(*self.world.look(compose(self.truth, [0, 0, math.pi])))
        belief = Belief(self.candidates, 0.05)
        belief.see(away, self.nodes, stored)
        self.assertFalse(belief.confirmed)
        self.assertEqual(belief.looks, 0)
        self.assertAlmostEqual(belief.best_cost, belief.nothing)       # every guess did as badly as "nothing to compare"
        np.testing.assert_array_equal(belief.log_belief, 0)            # so the belief is what it was
        # Memory: older looks fade at every look, also at one that does not count.
        belief = Belief(self.candidates, 0.05, memory=0.5)
        belief.see(fits, self.nodes, stored)
        after_one = belief.log_belief.copy()
        self.assertLess(after_one.min(), -1)                           # the look that fits did say something
        belief.see(away, self.nodes, stored)
        np.testing.assert_allclose(belief.log_belief, 0.5 * after_one, atol=1e-12)
        self.assertEqual(belief.looks, 1)
        # Keep: guesses that are far behind the best are not scored. Their cost is nan and their belief only fades.
        belief = Belief(self.candidates, 0.05, keep=3.0)
        first = belief.see(fits, self.nodes, stored)
        self.assertTrue(np.all(np.isfinite(first)))                    # before any look, every guess is scored
        ahead = belief.log_belief >= belief.log_belief.max() - 3.0
        self.assertLess(ahead.sum(), len(self.candidates) / 2)
        before = belief.log_belief.copy()
        second = belief.see(fits, self.nodes, stored)
        np.testing.assert_array_equal(np.isfinite(second), ahead)
        np.testing.assert_array_equal(belief.log_belief[~ahead], before[~ahead])

    def test_12_estimator_follows_the_robot_round_a_90_degree_corner(self):
        tape = ['forward'] * 12 + ['right'] * 6 + ['forward'] * 8
        poses = dead_reckon(tape)
        stored = [self.world.look(pose)[1] for pose in poses]
        steps = np.round(np.arange(-.6, .601, .2), 2)                  # a coarser grid than usual keeps the test quick
        belief = Belief(candidate_grid(poses[2], steps, steps, np.radians([-30, -15, 0, 15, 30])), 0.02, memory=0.8, keep=12.0)
        truth = compose(poses[2], [0.2, -0.2, TURN])                   # off the survey, and on the coarse grid
        # The robot turns to face along the survey, then repeats the survey's actions: it walks beside the route.
        for step, action in enumerate([None, 'left'] + tape[2:]):
            if action:
                belief.move(action)
                truth = compose(truth, ACTION_STEP[action])
            belief.see(LocalMap(*self.world.look(truth)), poses, stored)
            self.assertTrue(belief.confirmed, msg=f'nothing fitted at step {step}')
            miss = relative(truth, belief.pose_estimate())
            self.assertAlmostEqual(turn_between(0.0, miss[2]), 0, places=6, msg=f'heading wrong at step {step}')
            # In this toy room the position is known to one cell of the coarse grid (0.2 m each way), not better.
            self.assertLessEqual(math.hypot(miss[0], miss[1]), 0.2 * math.sqrt(2) + 1e-6, msg=f'position off at step {step}')
        self.assertEqual(belief.looks, len(tape))

    def test_13_survey_nodes_before_and_after_the_route_are_put_on_its_map(self):
        tape = ['left', 'left', 'forward', 'forward', 'right', 'forward', 'forward', 'forward', 'left', 'forward', 'right', 'forward']
        survey = dead_reckon(tape, start=(1.0, -2.0, math.radians(40)))
        graph = Graph()
        for index in range(len(survey)):
            graph.add(None, None, [tape[index - 1]] if index else None)
        route_nodes = [4, 5, 6, 7, 8]
        on_route_map = [relative(survey[4], pose) for pose in survey]  # the route's map: its first node is the origin
        before, poses_before, after, poses_after = survey_around(graph, route_nodes, on_route_map[4], on_route_map[8])
        self.assertEqual(before, [3, 2, 1, 0])                         # nearest first
        self.assertEqual(after, [9, 10, 11, 12])
        for node, pose in zip(before + after, poses_before + poses_after):
            np.testing.assert_allclose(wrap(pose), wrap(on_route_map[node]), atol=1e-12)
        before, _, after, _ = survey_around(graph, route_nodes, on_route_map[4], on_route_map[8], before=2, after=1)
        self.assertEqual((before, after), ([3, 2], [9]))


class Piece4Controller(unittest.TestCase):
    def test_1_bearing_is_the_turn_that_faces_the_point(self):
        self.assertAlmostEqual(bearing([0, 0, 0], [0, 2]), 0)                               # straight ahead
        self.assertAlmostEqual(bearing([0, 0, 0], [1, 1]), math.radians(45))                # ahead and to the right
        self.assertAlmostEqual(bearing([0, 0, 0], [-1, 0]), math.radians(-90))              # hard left
        self.assertAlmostEqual(bearing([1, 1, math.radians(90)], [3, 1]), 0)                # the robot already faces along x
        self.assertAlmostEqual(bearing([1, 1, math.radians(30)], [1, 4]), math.radians(-30))

    def test_2_lookahead_point_runs_along_the_route_and_straight_on_past_its_end(self):
        poses = dead_reckon(['forward'] * 4 + ['right'] * 6 + ['forward'] * 4 + ['left', 'left'])   # ends with two turns
        along = arclength(poses)
        np.testing.assert_allclose(lookahead_point(poses, along, 0, 0.3), [0, 0.3], atol=1e-9)
        np.testing.assert_allclose(lookahead_point(poses, along, 2, 0.6), [0.3, 0.6], atol=1e-9)    # round the corner
        np.testing.assert_allclose(final_direction(poses, along), [1, 0], atol=1e-9)                # the last MOVE, not the last turn
        np.testing.assert_allclose(lookahead_point(poses, along, 13, 0.6), [0.6 + 0.45, 0.6], atol=1e-9)
        self.assertIsNone(final_direction(dead_reckon(['left', 'left']), arclength(dead_reckon(['left', 'left']))))

    def test_3_steer_turns_only_when_a_turn_helps(self):
        self.assertEqual(steer(math.radians(7)), 'forward')
        self.assertEqual(steer(math.radians(8)), 'right')
        self.assertEqual(steer(math.radians(-8)), 'left')
        self.assertEqual(steer(math.radians(8), last_turn='left'), 'forward')      # undoing the last turn needs 15 degrees
        self.assertEqual(steer(math.radians(16), last_turn='left'), 'right')
        self.assertEqual(steer(math.radians(-8), last_turn='left'), 'left')        # turning further the same way does not

    def test_4_reached_the_end(self):
        poses = dead_reckon(['forward'] * 10)                                      # 1.5 m straight along z
        along = arclength(poses)
        self.assertFalse(reached_the_end(poses, along, [0.0, 1.5, 0.0], 3, 0.6))   # lookahead point still on the route: not asked
        self.assertFalse(reached_the_end(poses, along, [0.3, 1.2, 0.0], 8, 0.6))   # 0.3 m short and 0.3 m to the side
        self.assertTrue(reached_the_end(poses, along, [0.1, 1.42, 0.0], 9, 0.6))   # within 0.15 m
        self.assertTrue(reached_the_end(poses, along, [0.4, 1.55, 0.0], 9, 0.6))   # level with the last node

    def test_5_on_a_straight_route_the_robot_ends_within_the_band(self):
        poses = dead_reckon(['forward'] * 200)
        along = arclength(poses)
        lookahead = 0.6
        band = (lookahead + STEP / 2) * math.tan(TURN / 2)                         # 8.9 cm
        for sideways in np.round(np.arange(-0.6, 0.601, 0.1), 2):
            for turns in (-2, -1, 0, 1, 2):
                pose, at, last_turn, offsets_seen, actions = np.array([sideways, 0.3, turns * TURN]), 0, None, [], []
                for _ in range(70):
                    at = progress(poses, along, pose, at)
                    action = steer(bearing(pose, lookahead_point(poses, along, at, lookahead)), last_turn)
                    if action != 'forward':
                        last_turn = action
                    offsets_seen.append(abs(pose[0]))
                    actions.append(action)
                    pose = compose(pose, ACTION_STEP[action])
                self.assertLessEqual(max(offsets_seen[20:]), band + 1e-9, msg=f'start {sideways} m, {15 * turns} degrees')
                self.assertNotIn('left', actions[30:])                              # once settled it only goes forward
                self.assertNotIn('right', actions[30:])
                for action, now, after in zip(actions, offsets_seen, offsets_seen[1:]):
                    if action == 'forward' and now > band + 1e-9:                   # outside the band every step gains 3.9 cm
                        self.assertGreaterEqual(now - after, STEP * math.sin(TURN) - 1e-9)

    def test_6_the_whole_method_follows_a_route_round_a_90_degree_corner(self):
        world = ToyWorld()
        tape = ['forward'] * 12 + ['right'] * 6 + ['forward'] * 8
        poses = dead_reckon(tape)
        graph = Graph()                                                             # built the way benchmark.py builds it
        for index, pose in enumerate(poses):
            patches = world.look(pose)[1]
            graph.add(patches, normalize(patches.mean(axis=(0, 1))), [tape[index - 1]] if index else None)
        route_nodes = list(range(2, len(poses)))
        goal = compose(poses[-1], [0.15, -0.10, TURN])
        follower = ClosedLoopFollower(graph, route_nodes, world.look(goal)[1], 3)
        truth = compose(poses[2], [0.25, -0.10, TURN])                              # where the robot really starts
        handover = None
        for step in range(80):
            depth, patches = world.look(truth)
            action, info = follower.act(patches, None, depth)
            if info['mode'] == 'goal_mpc' and handover is None:
                handover = truth.copy()                                             # where the follower hands over to the goal MPC
            if action == 'stop':
                break
            if handover is None and step > 10:                                      # once on the route it stays near it
                gaps = np.hypot(poses[2:, 0] - truth[0], poses[2:, 1] - truth[1])
                self.assertLessEqual(gaps.min(), 0.35, msg=f'off the route at step {step}')
            truth = compose(truth, ACTION_STEP[action])
        self.assertIsNotNone(handover, msg='the follower never reached the end of the route')
        miss = relative(poses[-1], handover)
        self.assertLessEqual(math.hypot(miss[0], miss[1]), 0.25)                    # it arrives at the last node
        self.assertLessEqual(abs(turn_between(0.0, miss[2])), TURN + 1e-9)          # facing the way that node faces
        followed = sum(info['mode'] != 'goal_mpc' for info in follower.trace)
        self.assertLessEqual(followed, len(route_nodes) - 1 + 12)                   # without many more actions than the survey
        saved = follower.record()                                                   # what benchmark.py saves: short lines of text
        json.dumps(saved)
        self.assertEqual(len(saved['steps']), followed + 1)                         # every following decision, then the handover
        mode, at, node, scored, x, z, heading, best, *flags = saved['steps'][0].split()
        self.assertEqual((mode, at, int(scored)), ('follow', '0', len(follower.belief.candidates)))
        self.assertEqual(flags, ['confirmed'])                                      # the first look fitted: no looking around
        self.assertAlmostEqual(float(best), follower.trace[0]['best'], places=3)
        np.testing.assert_allclose([float(x), float(z), math.radians(float(heading))], follower.trace[0]['pose'], atol=1e-3)
        self.assertEqual(saved['steps'][-1].split()[0], 'goal_mpc')
        self.assertEqual(len(saved['costs']), follower.RECORD)                      # the first looks' costs, one per start guess
        self.assertEqual(len(saved['costs'][0].split()), len(follower.belief.candidates))

    def test_7_a_route_that_never_moves_goes_straight_to_the_goal_mpc(self):
        world = ToyWorld()
        graph = Graph()
        patches = world.look([0.0, 0.0, 0.0])[1]
        graph.add(patches, normalize(patches.mean(axis=(0, 1))))
        follower = ClosedLoopFollower(graph, [0], patches, 3)
        depth, seen = world.look([0.1, 0.0, 0.0])
        action, info = follower.act(seen, None, depth)
        self.assertEqual(info['mode'], 'goal_mpc')
        self.assertIn(action, ACTIONS + ('stop',))
        self.assertEqual(follower.record()['steps'], [])                            # nothing was followed, so nothing is recorded


    @staticmethod
    def follow(tape, first, start_offset, seen=None, start=(0., 0., 0.), limit=80):
        """Run the whole method in the toy room until it hands over to the goal MPC.

        tape: the survey's actions.  first: the route begins at this survey node.  start_offset: where the robot
        really starts, seen from that node.  seen: the room the robot looks at (default: the surveyed one).
        Returns (follower, decisions, the true pose at the handover or None, the survey's poses).
        A decision is (action, info, the true pose it was made at).
        """
        world = ToyWorld()
        poses = dead_reckon(tape, start=start)
        graph = Graph()
        for index, pose in enumerate(poses):
            patches = world.look(pose)[1]
            graph.add(patches, normalize(patches.mean(axis=(0, 1))), [tape[index - 1]] if index else None)
        follower = ClosedLoopFollower(graph, list(range(first, len(poses))), world.look(poses[-1])[1], 3)
        truth, decisions = compose(poses[first], start_offset), []
        for _ in range(limit):
            depth, patches = (seen or world).look(truth)
            action, info = follower.act(patches, None, depth)
            if info['mode'] == 'goal_mpc':
                return follower, decisions, truth, poses
            decisions.append((action, info, truth.copy()))
            truth = compose(truth, ACTION_STEP[action])
        return follower, decisions, None, poses

    def test_8_it_looks_around_before_its_first_step_when_nothing_fits(self):
        # The robot starts turned 60 degrees away from the way the survey faces. No node faces within 37.5 degrees of
        # that, so its first look fits nothing. It must turn until a look fits, and only then step.
        for turned in (4 * TURN, -4 * TURN):
            follower, decisions, handover, poses = self.follow(['forward'] * 16, 2, [0.2, -0.1, turned])
            self.assertEqual(decisions[0][1]['mode'], 'look')
            self.assertIn(decisions[0][0], ('left', 'right'))
            first_step = [action for action, _, _ in decisions].index('forward')
            fitted = [index for index, (_, info, _) in enumerate(decisions) if info.get('confirmed')]
            self.assertLess(fitted[0], first_step, msg='it stepped before any look had fitted')
            self.assertTrue(all(info['mode'] == 'look' for _, info, _ in decisions[:fitted[0]]))
            self.assertLessEqual(fitted[0], follower.LOOK_AROUND)
            _, info, truth = decisions[first_step]                              # when it steps, it knows which way it faces
            estimate = compose(poses[2], info['pose'])                          # info['pose'] is on the route's own map
            self.assertLess(abs(turn_between(truth[2], estimate[2])), math.radians(1))   # (it is saved to 3 decimals)
            self.assertIsNotNone(handover, msg='it never reached the end of the route')
            miss = relative(poses[-1], handover)
            self.assertLessEqual(math.hypot(miss[0], miss[1]), 0.30)

    def test_9_when_nothing_ever_fits_it_stops_looking_and_walks_the_route_blind(self):
        # The robot looks at a different room from the one that was surveyed: no look can fit.
        follower, decisions, handover, poses = self.follow(['forward'] * 16, 2, [0.2, -0.1, 0.0], seen=ToyWorld(seed=99))
        self.assertFalse(any(info.get('confirmed') for _, info, _ in decisions))
        looking = [action for action, info, _ in decisions if info['mode'] == 'look']
        self.assertEqual(len(looking), follower.LOOK_AROUND)
        self.assertEqual([info['mode'] for _, info, _ in decisions[:follower.LOOK_AROUND]], ['look'] * follower.LOOK_AROUND)
        self.assertNotIn('forward', looking)
        self.assertEqual(looking.count('left'), looking.count('right'))        # it ends up facing the way it started
        # After that it takes itself to have started on the route's first node, and walks the route by dead reckoning.
        self.assertEqual([action for action, _, _ in decisions[follower.LOOK_AROUND:]], ['forward'] * 14)
        self.assertIsNotNone(handover)
        np.testing.assert_allclose(relative(poses[-1], handover), [0.2, -0.1, 0.0], atol=1e-9)   # the start error, carried along

    def test_10_a_step_the_depth_view_calls_blocked_is_still_taken(self):
        # The survey runs straight at a wall and ends 0.2 m from it. LocalMap.collision calls the last step blocked,
        # although the survey itself took it. The follower takes it too, and notes the flag for the report.
        follower, decisions, handover, poses = self.follow(['forward'] * 12, 2, [0.1, -0.1, 0.0], start=(0.0, 5.0, 0.0))
        flagged = [action for action, info, _ in decisions if info.get('blocked')]
        self.assertGreater(len(flagged), 0)
        self.assertEqual(set(flagged), {'forward'})
        self.assertIsNotNone(handover, msg='it never reached the end of the route')
        self.assertTrue(any(line.split()[-1] == 'blocked' for line in follower.record()['steps']))


class HookInBenchmark(unittest.TestCase):
    """benchmark.run_trial with closed_loop in it, run in the toy room. A slip in the lines added to benchmark.py shows here."""

    @classmethod
    def setUpClass(cls):
        cls.world = ToyWorld()
        cls.tape = ['right', 'right'] + ['forward'] * 8                 # a survey that begins with two turns, 1.2 m long
        cls.poses = dead_reckon(cls.tape, start=(0.5, 1.0, math.radians(30)))
        cls.graph = Graph()
        for index, pose in enumerate(cls.poses):
            patches, descriptor = toy_encoder(cls.world.look(pose)[1])
            cls.graph.add(patches, descriptor, [cls.tape[index - 1]] if index else None)

    def trial(self, method):
        from benchmark import run_trial                                 # imported here: Pieces 1 to 4 can be checked without it
        goal = self.poses[-1]                                           # the robot starts on the first node; the goal is the last
        goal_patches, goal_descriptor = toy_encoder(self.world.look(goal)[1])
        episode = {'id': 'toy', 'start': list(self.poses[0])}
        return run_trial(ToyRobot(self.world), episode, self.graph, goal_patches, goal_descriptor,
                         np.array([goal[0], 0.0, -goal[1]]), goal[2], method, toy_encoder, local_budget=10)

    def test_1_the_follower_gets_the_whole_route(self):
        result = self.trial('closed_loop')
        self.assertEqual((result['start_node'], result['goal_node']), (0, len(self.tape)))
        self.assertEqual(result['route_tape'], 'RRFFFFFFFF')
        steps = [line.split() for line in result['follower']['steps']]
        # The follower numbers the route's nodes from 0, and it reaches the last one: node number len(tape).
        # One less means the route came without its first node (route_nodes must begin with start_node).
        self.assertEqual(max(int(step[1]) for step in steps), len(self.tape),
                         msg='route_nodes must be [start_node] + the nodes after it')
        mode, at, node, scored, x, z, heading, best = steps[0][:8]
        # The robot stands on the first node, facing the way it faces. Its first look fits, and its estimate says so.
        self.assertEqual(steps[0][8:], ['confirmed'])
        self.assertAlmostEqual(float(heading), 0.0, msg='the follower is not centred on the retrieved start node')
        self.assertLessEqual(math.hypot(float(x), float(z)), 0.45)
        # The true poses saved for the report: one per decision, as "x z heading" on the map.
        self.assertEqual(len(result['true_poses']), len(result['follower']['steps']))
        np.testing.assert_allclose([float(value) for value in result['true_poses'][0].split()], [0.5, 1.0, 30.0], atol=1e-3)

    def test_2_the_other_methods_run_as_before(self):
        replay = self.trial('graph_replay')
        self.assertEqual(replay['action_trace'], self.tape + ['stop'])   # the recorded actions, then STOP
        self.assertEqual(replay['graph_actions'], len(self.tape))
        # "local variable 'replay' referenced before assignment" below: the lines added after graph_latency sit
        # inside the "if method != 'local_mpc':" block. They belong after it, one level out.
        for method in ('graph_mpc', 'local_mpc'):
            result = self.trial(method)
            self.assertNotIn('follower', result)
            self.assertIn(result['termination'], ('stop', 'budget'))
        self.assertIsNone(result['start_node'])                          # local_mpc never touches the graph


if __name__ == '__main__':
    unittest.main()
