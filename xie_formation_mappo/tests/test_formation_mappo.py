import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pybullet as p
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _project import ROOT

from robot_rl.tasks.formation_navigation.env import FormationPyBulletEnv
from xie_formation_mappo.sim.world import DYNAMIC_RADIUS
from xie_formation_mappo.tasks.formation_navigation.config import EnvironmentConfig
from xie_formation_mappo.tasks.formation_navigation.env import FormationNavigationEnv
from xie_formation_mappo.tasks.formation_navigation.rewards import laplacian
from xie_formation_mappo.training.config import load_config
from xie_formation_mappo.training.mappo import generalized_advantage, tensor_observation
from xie_formation_mappo.training.policy import FormationPolicy


def settings(**overrides):
    config = load_config(ROOT / "configs/experiments/formation_mappo.yaml")
    return replace(EnvironmentConfig(**config["environment"]), **overrides)


class EnvironmentTests(unittest.TestCase):
    def test_dense_forest_obstacle_paths_have_disjoint_swept_footprints(self):
        env = FormationNavigationEnv(settings(scenario="mixed", map="forest", dynamic_count=5))
        try:
            env.reset(seed=1029)
            paths = env.world.crossings
            self.assertEqual(len(paths), 5)
            for i, path in enumerate(paths):
                for other in paths[i + 1:]:
                    self.assertGreaterEqual(path.distance_to_parallel_path(other.center, other.half_length),
                                            2 * DYNAMIC_RADIUS)
        finally:
            env.close()

    def test_seven_car_static_scene_matches_affine_rl(self):
        env = FormationNavigationEnv(settings(followers=True))
        reference = FormationPyBulletEnv(obstacle_map="car-like-random", enable_followers=True)
        try:
            obs, _ = env.reset(seed=1001)
            reference.reset(seed=1001)
            self.assertEqual(env.world.obstacles, reference.world.obstacles)
            np.testing.assert_allclose(env.world.robot_states()[0], reference.world.robot_states()[0], atol=1e-9)
            np.testing.assert_allclose(env.goal, reference.goal_position)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertTrue(obs["dynamic_mask"].all())
        finally:
            env.close()
            reference.close()

    def test_default_three_car_curriculum_matches_affine_rl(self):
        for scenario, obstacle_count in (("open", 0), ("static", 23)):
            with self.subTest(scenario=scenario):
                env = FormationNavigationEnv(settings(scenario=scenario))
                reference = FormationPyBulletEnv(enable_obstacles=(scenario == "static"),
                                                 obstacle_map=env.settings.map, enable_followers=False)
                try:
                    obs, _ = env.reset(seed=1000)
                    reference.reset(seed=1000)
                    self.assertEqual(len(env.world.robot_ids), 3)
                    self.assertEqual(len(env.world.obstacle_ids), obstacle_count)
                    self.assertFalse(env.world.crossings)
                    self.assertEqual(env.world.obstacles, reference.world.obstacles)
                    np.testing.assert_allclose(env.world.robot_states()[0], reference.world.robot_states()[0])
                    np.testing.assert_allclose(env.goal, reference.goal_position)
                    self.assertEqual(env.action_space.shape, (3, 2))
                    self.assertTrue(env.observation_space.contains(obs))
                    self.assertEqual(obs["neighbors"].shape, (3, 2, 5))
                    self.assertTrue(obs["dynamic_mask"].all())

                    _, reward, _, _, info = env.step(np.zeros(env.action_space.shape))
                    measured = reference._measure_formation(env.world.robot_states()[0])
                    self.assertTrue(np.isfinite(reward))
                    self.assertEqual(info["agent_rewards"].shape, (3,))
                    self.assertEqual(info["formation_error"], measured.tracking_error)
                    self.assertAlmostEqual(info["goal_distance"], measured.goal_distance)
                    self.assertAlmostEqual(info["shape_error"], measured.shape_error)
                    self.assertLess(info["laplacian_error"], 1e-4)
                finally:
                    env.close()
                    reference.close()

    def test_crossings_move_as_collision_bodies_and_reset_deterministically(self):
        env = FormationNavigationEnv(settings(scenario="mixed"))
        try:
            env.reset(seed=1002)
            points, velocities = env.world.dynamic_states()
            obs, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
            self.assertFalse(terminated, info)
            next_points, _ = env.world.dynamic_states()
            self.assertTrue(np.all(np.linalg.norm(next_points - points, axis=1) > 0))
            self.assertTrue(env.observation_space.contains(obs))
            np.testing.assert_allclose(np.linalg.norm(velocities, axis=1), env.settings.dynamic_speed)
            client = env.world.client_id
            crossing = env.world.crossings[0]
            physical_position, _ = p.getBasePositionAndOrientation(crossing.body, physicsClientId=client)
            np.testing.assert_allclose(physical_position[:2], next_points[0])
            robot = env.world.robots[0]
            car_position, _ = p.getBasePositionAndOrientation(robot.body, physicsClientId=client)
            p.resetBasePositionAndOrientation(crossing.body, (*car_position[:2], 0.35), (0, 0, 0, 1),
                                              physicsClientId=client)
            p.performCollisionDetection(physicsClientId=client)
            self.assertEqual(env.world._collision_reason(), "Crash_Dynamic")
            env.reset(seed=1002)
            np.testing.assert_allclose(env.world.dynamic_states()[0], points)
        finally:
            env.close()


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_masked_obstacles_do_not_change_action_or_value(self):
        torch.manual_seed(0)
        env = FormationNavigationEnv(settings(scenario="open"))
        try:
            obs, _ = env.reset(seed=1)
            obs = tensor_observation(obs, "cpu")
            policy = FormationPolicy().eval()
            with torch.no_grad():
                mean = policy.distribution(obs).mean
                value = policy.value(obs)
                obs["dynamic"] = torch.full_like(obs["dynamic"], 500.0)
                torch.testing.assert_close(policy.distribution(obs).mean, mean)
                torch.testing.assert_close(policy.value(obs), value)
        finally:
            env.close()

    def test_truncation_bootstraps_but_does_not_cross_episode_boundary(self):
        rewards = torch.tensor([[[1.0]], [[4.0]], [[10.0]]])
        values = torch.tensor([[[0.0]], [[0.0]], [[0.0]]])
        next_values = torch.tensor([[[0.0]], [[2.0]], [[10.0]]])
        terminal = torch.tensor([[False], [False], [True]])
        ended = torch.tensor([[False], [True], [True]])
        advantages = generalized_advantage(rewards, values, next_values, terminal, ended, 0.5, 1)
        torch.testing.assert_close(advantages[:, 0, 0], torch.tensor([3.5, 5.0, 10.0]))

    def test_laplacian_shape_is_pose_invariant_but_size_is_measured(self):
        triangle = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])
        rotated = triangle @ np.array([[0, -1], [1, 0]]) + [3, 1]
        np.testing.assert_allclose(laplacian(triangle, True), laplacian(2 * rotated, True))
        np.testing.assert_allclose(laplacian(rotated, False), laplacian(triangle, False))
        self.assertGreater(np.linalg.norm(laplacian(rotated, False) - laplacian(2 * rotated, False)), 0)


if __name__ == "__main__":
    unittest.main()
