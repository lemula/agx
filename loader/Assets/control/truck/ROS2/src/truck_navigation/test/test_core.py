import math
import unittest
import numpy as np
from truck_navigation.core import (Segment, ResourceManager, clearance, dense_path,
                                   footprint, pure_pursuit, split_path, step, straight_dock, rollout_controls, Follower)


class CoreTests(unittest.TestCase):
    def test_reverse_steering_geometry(self):
        state = np.zeros(5)
        steering = pure_pursuit(state, np.array([-1., .1, 0.]))
        self.assertGreater(steering, 0)
        next_state = step(np.array([0., 0., 0., -.15, steering]), 0, 0, .1)
        self.assertLess(next_state[2], 0)
        self.assertGreater(next_state[1], 0)

    def test_front_overhang_hits_wall_while_axle_clear(self):
        self.assertLess(clearance([0, 0, 0], [], [-2, -2, .6, 2])[0], 0)
        self.assertGreater(clearance([0, 0, 0], [], [-2, -2, 2, 2])[0], .1)

    def test_obstacle_inside_footprint(self):
        self.assertLess(clearance([0, 0, .2], [[.1, -.1, .2, .1]], [-3, -3, 3, 3])[0], 0)

    def test_cusp_keeps_body_heading(self):
        parts = split_path(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0]]))
        self.assertEqual([p.direction for p in parts], [1, -1])
        self.assertEqual(parts[1].points[-1, 2], 0)

    def test_projection_does_not_jump_to_crossing(self):
        points = np.column_stack([np.linspace(0, 8, 401), np.zeros(401), np.zeros(401)])
        segment = Segment(points, 1)
        arc, _ = segment.project(np.array([7, 0, 0]))
        self.assertLess(arc, 2)

    def test_reverse_dock_alignment_required(self):
        with self.assertRaises(ValueError):
            straight_dock(np.array([0, .2, 0]), np.array([-1, 0, 0]))
        segment = straight_dock(np.array([0, 0, 0]), np.array([-1.5, 0, 0]))
        self.assertEqual(segment.direction, -1)

    def test_sweep_checks_rotation_between_endpoints(self):
        points = np.array([[0, 0, 0], [0, 0, math.pi / 2]])
        sweep = dense_path(points)
        self.assertGreater(len(sweep), 40)
        self.assertTrue(any(abs(p[2] - math.pi / 4) < .05 for p in sweep))

    def test_resources_atomic_and_fifo(self):
        resources = ResourceManager()
        self.assertTrue(resources.acquire('truck_1', ['lane', 'dump']))
        self.assertFalse(resources.acquire('truck_2', ['lane', 'dump']))
        self.assertEqual(resources.owners['dump'], 'truck_1')
        resources.release('truck_1')
        self.assertTrue(resources.acquire('truck_2', ['lane', 'dump']))

    def test_vector_rollout_matches_midpoint_model_in_both_directions(self):
        controls = np.array([[.1, .02], [-.1, -.01], [.05, .03]] * 5)
        for velocity in [.2, -.15]:
            state = np.array([1., 2., .4, velocity, .1])
            expected = [state]
            for a, rate in controls:
                expected.append(step(expected[-1], a, rate, .15))
            np.testing.assert_allclose(rollout_controls(state, controls, .15), expected, atol=1e-12)

    def test_cusp_stop_does_not_relax_station_heading_tolerance(self):
        points=np.array([[0.,0.,0.],[1.,0.,0.]])
        state=np.array([.99,0.,math.radians(8),0.,0.])
        cusp=Follower(Segment(points,1),terminal=False)
        final=Follower(Segment(points,1),terminal=True)
        self.assertEqual(cusp.update(state,0.,.3,[],[-3,-3,3,3],.3)[2],'arrived')
        self.assertNotEqual(final.update(state,0.,.3,[],[-3,-3,3,3],.3)[2],'arrived')


if __name__ == '__main__':
    unittest.main()
