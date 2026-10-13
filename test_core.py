import unittest
import numpy as np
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

if __name__=='__main__': unittest.main()
