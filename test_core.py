from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
import benchmark
import collect_trajectories as tours
import relative_pose as rp
from navigation import Graph, LocalMap, Planner, feature_loss, motion, normalize, render_rgb_check


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.features=normalize(np.random.default_rng(4).normal(size=(16,16,12))).astype(np.float32)
        self.local=LocalMap(np.full((224,224),3.0),self.features)

    def test_identity_render(self):
        rendered,mask=self.local.render(np.zeros(3))
        self.assertTrue(mask.all())
        np.testing.assert_allclose(rendered,self.features)
        self.assertLess(abs(feature_loss(rendered,self.features,mask)),1e-6)

    def test_unknown_view_is_penalized(self):
        rendered,mask=self.local.render([0,0,np.pi])
        self.assertFalse(mask.any())
        self.assertEqual(feature_loss(rendered,self.features,mask),10.)

    def test_stop_when_already_at_goal(self):
        chosen,_=Planner().plan(self.local,self.features)
        self.assertEqual(chosen,'stop')

    def test_rgb_projection_identity(self):
        rgb=np.random.default_rng(7).integers(0,256,(224,224,3),dtype=np.uint8)
        rendered,mask=render_rgb_check(rgb,np.full((224,224),3.),np.zeros(3))
        self.assertTrue(mask.all())
        np.testing.assert_array_equal(rendered,rgb)

    def test_minimum_separation_follows_survey_around_a_bend(self):
        # Start and goal are 0.5 m apart in this test geometry. The recorded
        # route travels 4.1 m and includes one in-place turn.
        points = np.array([[0,0,0], [0,0,0], [0,0,1.8], [.5,0,1.8], [.5,0,0]])
        endpoints = [[0,0,-.2], [.5,0,-.2]]
        env = Mock()
        env.reset.side_effect = [(np.array([8]), None), (np.array([9]), None)]
        env.position.side_effect = [endpoints[1], endpoints[0], *points]
        episode = dict(id='bend', group='long', start=endpoints[0], goal=endpoints[1],
                       start_anchor=0, goal_anchor=4, along_survey_m=4.1,
                       straight_line_m=.5, geodesic_m=.5)
        views = [(None, np.array([i]), None) for i in range(len(points))]
        with patch.object(benchmark, 'survey', return_value=views), patch.object(
            benchmark, 'geodesic', side_effect=lambda env, a, b: np.linalg.norm(np.subtract(a, b))
        ):
            benchmark.prepare_episode(env, episode, encoder=None)

    def test_anchor_uses_walkable_distance_when_a_wall_is_close(self):
        points = np.array([[.1,0,0], [.3,0,0], [2.,0,0]])
        with patch.object(benchmark, 'geodesic', side_effect=[4., .35]):
            index, distance = benchmark.nearest_survey_anchor(None, points, np.zeros(3))
        self.assertEqual((index, distance), (1, .35))

    def test_turn_direction_and_action_selection(self):
        pose=motion(np.zeros(3),'right')
        self.assertGreater(motion(pose,'forward')[0],0)
        target,mask=self.local.render(pose)
        chosen,_=Planner(horizon=1).plan(self.local,target)
        self.assertEqual(chosen,'right')

    def test_occlusion_uses_nearest_surface(self):
        self.local.points=np.array([[0.,0.,3.],[0.,0.,1.]])
        self.local.features=np.array([[1.,0.],[0.,1.]])
        rendered,mask=self.local.render(np.zeros(3))
        np.testing.assert_equal(rendered[8,8],[0,1])

    def test_directed_graph_does_not_invent_reverse_actions(self):
        graph=Graph()
        graph.add(self.features,np.array([1.,0.]))
        graph.add(self.features,np.array([0.,1.]),['left','forward'])
        self.assertEqual(graph.route(0,1),[(1,['left','forward'])])
        with self.assertRaises(ValueError): graph.route(1,0)

    def test_route_minimizes_actions_instead_of_edges(self):
        graph=Graph()
        for _ in range(3):
            graph.add(self.features,np.array([1.,0.]))
        graph.edges[0]=[(2,['left','left','forward']),(1,['forward'])]
        graph.edges[1]=[(2,['right'])]
        self.assertEqual(graph.route(0,2),[(1,['forward']),(2,['right'])])

    def test_node_retrieval_uses_descriptor_similarity(self):
        graph=Graph()
        graph.add(self.features,np.array([1.,0.]))
        graph.add(self.features,np.array([0.,1.]))
        self.assertEqual(graph.nearest(normalize(np.array([.1,.9]))),1)

    def test_house_rooms_are_separated_by_floor_level(self):
        # Two identical 2 m floor outlines, one storey apart, in MP3D house-file syntax.
        square = [(0, 0), (2, 0), (2, 2), (0, 2)]
        lines = ['R  0 0  0 0  b  1 1 0  0 0 0  2 2 2.5  2.5  0 0 0 0',
                 'R  1 1  0 0  k  1 1 3  0 0 3  2 2 5.5  2.5  0 0 0 0',
                 'S  0 0  0  F  1 1 0  0 0 1  0 0 0  2 2 0  0 0 0 0 0',
                 'S  1 1  0  F  1 1 3  0 0 1  0 0 3  2 2 3  0 0 0 0 0']
        lines += [f'V  {4*s+i} {s}  F  {x} {y} {3*s}  0 0 1  0 0 0' for s in (0, 1) for i, (x, y) in enumerate(square)]
        with TemporaryDirectory() as folder:
            house = Path(folder) / 'scan.house'
            house.write_text('\n'.join(lines))
            rooms = tours.read_rooms(house)
        # Scan (x, y, z) is Habitat world (x, z, -y); navmesh points sit slightly above the floor.
        point = np.array([1., .07, -1.])
        self.assertEqual([r.label for r in rooms], ['b', 'k'])
        self.assertIs(tours.room_at(rooms, point), rooms[0])
        self.assertIs(tours.room_at(rooms, point + [0, 3, 0]), rooms[1])
        self.assertIsNone(tours.room_at(rooms, np.array([3., .07, -1.])))
        self.assertAlmostEqual(tours.edge_distance(rooms[0].floors[0][0], np.array([.5, 1.])), .5)

    def test_room_tour_is_a_short_open_path(self):
        x = np.array([0., 5., 1., 4., 2., 9.])
        distances = np.abs(x[:, None] - x[None])
        order = tours.tour_order(distances)
        self.assertEqual(sorted(order), list(range(6)))
        self.assertEqual(sum(distances[a, b] for a, b in zip(order, order[1:])), 9.)

    def test_coverage_stops_start_in_open_space_and_cover_every_sample(self):
        points = np.c_[np.arange(11.), np.zeros(11), np.zeros(11)]
        clearance = np.array([0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0.])
        stops = tours.coverage_stops(points, clearance, lambda a, b: float(np.linalg.norm(a - b)), 3.)
        self.assertEqual([i for i, _ in stops], [5, 1, 9])
        self.assertEqual(sorted(set().union(*(covered for _, covered in stops))), list(range(11)))

    def test_vectorized_prediction_matches_render_and_feature_loss(self):
        rng = np.random.default_rng(5)
        depth = rng.uniform(.5, 6, (224, 224))
        depth[100:140, 60:120] = np.nan   # holes like missing mesh
        local = LocalMap(depth, self.features)
        poses = np.c_[rng.uniform(-.8, .8, 40), rng.uniform(-.8, .8, 40), rng.uniform(-.8, .8, 40)]
        patches = local.render_many(poses)
        goal = normalize(rng.normal(size=(16, 16, 12))).astype(np.float32)
        for weight in (.4, 0.):
            losses = Planner(coverage_weight=weight).pose_losses(local, poses, goal)
            for pose, row, loss in zip(poses, patches, losses):
                mask, source = local.visible_patches(pose)
                np.testing.assert_array_equal(row >= 0, mask.reshape(-1))
                np.testing.assert_array_equal(row[mask.reshape(-1)], local.patch[source])
                pred, mask = local.render(pose)
                self.assertAlmostEqual(loss, feature_loss(pred, goal, mask, weight), places=5)
        np.testing.assert_array_equal(local.collides_many(poses[:, :2]), [local.collision(p) for p in poses])

    def test_pose_search_finds_a_target_beside_the_robot(self):
        # Distinct patches at varied depths (parallax separates sideways motion from turning, unlike a
        # flat wall); the target view is taken 0.5 m to the right, which no 3-step action sequence reaches.
        depth = np.repeat(np.repeat(np.random.default_rng(9).uniform(1, 5, (16, 16)), 14, 0), 14, 1)
        local = LocalMap(depth, self.features)
        truth = np.array([.5, 0., 0.])
        target, mask = local.render(truth)
        target[~mask] = self.features[0, 0]
        pose, _ = Planner(coverage_weight=0.).search_pose(local, target)
        np.testing.assert_allclose(pose, truth, atol=1e-9)

    def test_pose_contrast_is_high_for_a_target_in_view_and_low_for_an_unrelated_one(self):
        depth = np.repeat(np.repeat(np.random.default_rng(9).uniform(1, 5, (16, 16)), 14, 0), 14, 1)
        local = LocalMap(depth, self.features)
        planner = Planner(coverage_weight=0.)
        target, mask = local.render(np.array([.5, 0., 0.]))
        target[~mask] = self.features[0, 0]
        unrelated = normalize(np.random.default_rng(2).normal(size=(16, 16, 12))).astype(np.float32)
        contrasts = []
        for goal in (target, unrelated):
            pose, loss = planner.search_pose(local, goal)
            contrasts.append(planner.pose_contrast(local, goal, pose, loss))
        self.assertGreater(contrasts[0], .2)
        self.assertLess(contrasts[1], .05)

    def test_go_to_turns_in_place_until_the_target_is_seen(self):
        calls, taken = [], []

        def estimate(rgb, depth, prior):
            calls.append(prior)
            return ((0., .5, 0.), rp.MIN_UPDATE) if len(taken) >= 3 else (None, 0)

        def step(action):
            taken.append(action)
            return None, None
        rp.goto(None, None, estimate, step, 10, .1, look=5)
        self.assertEqual(taken[:3], ['right'] * 3)
        self.assertEqual(taken[3], 'forward')
        taken.clear()
        rp.goto(None, None, lambda *_: (None, 0), step, 10, .1, look=2)
        self.assertEqual(taken, ['right'] * 2)  # gives up after look turns

    def test_go_to_replaces_a_wrong_first_estimate_once_two_estimates_agree(self):
        truth = [(0., .9, 0.)]   # the real target in the robot frame, moved with every action
        calls = []

        def estimate(rgb, depth, prior):
            calls.append(prior)
            return ((-.8, .3, 0.) if len(calls) == 1 else truth[0]), rp.MIN_UPDATE

        def step(action):
            truth[0] = rp.after(truth[0], action)
            return None, None
        for reacquire, reached in ((True, True), (False, False)):
            truth[0], calls[:] = (0., .9, 0.), []
            _, _, target, _ = rp.goto(None, None, estimate, step, 40, .1, reacquire=reacquire)
            self.assertEqual(np.hypot(*truth[0][:2]) <= .2, reached)

    def test_planar_registration_recovers_a_known_pose(self):
        rng = np.random.default_rng(3)
        node = np.c_[rng.uniform(-2, 2, 256), rng.uniform(-1, 1, 256), rng.uniform(1, 5, 256)].reshape(16, 16, 3)
        x, z, yaw = .3, -.2, np.radians(10)
        # The same patches seen from a camera at (x, z, yaw) in the node frame.
        view = node.copy()
        view[..., [0, 2]] = (node[..., [0, 2]] - [x, z]) @ rp.mat(yaw)
        feats = normalize(rng.normal(size=(16, 16, 32)))
        ok = np.ones((16, 16), bool)
        est, inliers = rp.register_3d(view, ok, feats, node, ok, feats, rng)
        np.testing.assert_allclose(est, (x, z, yaw), atol=1e-6)
        self.assertEqual(inliers, 256)
        np.testing.assert_allclose(rp.invert(rp.invert(est)), est, atol=1e-9)

    def test_target_update_follows_the_motion_model(self):
        x, z, yaw = rp.after((0., 1., 0.), 'right')
        np.testing.assert_allclose((x, z, yaw), (-np.sin(rp.TURN), np.cos(rp.TURN), -rp.TURN), atol=1e-9)
        self.assertAlmostEqual(rp.after((0., 1., 0.), 'forward')[1], 1 - motion(np.zeros(3), 'forward')[1])

    def test_go_to_controller_turns_toward_a_target_beside_it_and_stops_on_arrival(self):
        self.assertEqual(rp.decide((.5, 0., 0.), .1, False)[0], 'right')
        self.assertEqual(rp.decide((0., .5, 0.), .1, False)[0], 'forward')
        self.assertEqual(rp.decide((.02, .03, np.radians(20)), .1, False)[0], 'right')
        self.assertIsNone(rp.decide((.02, .03, 0.), .1, False)[0])
        # Once near, the robot drives again only beyond hold x tolerance.
        self.assertIsNone(rp.decide((0., .18, 0.), .1, True)[0])
        self.assertEqual(rp.decide((0., .18, 0.), .1, True, hold=1.5)[0], 'forward')

    def test_pairs_follow_the_directed_tape_and_minimum_geodesic(self):
        draws = [dict(anchor=a, point=np.array([x, 0., 0.])) for a, x in [(5, 0.), (2, 1.), (9, 4.), (3, 0.)]]
        with patch.object(tours, 'sample_endpoint', side_effect=draws), patch.object(
                tours, 'geodesic', side_effect=lambda env, a, b: float(np.linalg.norm(a - b))):
            start, goal, distance = tours.sample_pair(None, None, None, None, None,
                                                      SimpleNamespace(directed=True, d_min=3.), None)
        # The first draw is 1 m apart; the second is reordered so the start precedes the goal.
        self.assertEqual((start['anchor'], goal['anchor'], distance), (3, 9, 4.))

if __name__=='__main__': unittest.main()
