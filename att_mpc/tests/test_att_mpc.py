import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import approx_fprime
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _project  # noqa: F401, E402

from att_mpc.controllers.mpc import PredictiveFilter
from att_mpc.tasks.cooperative_navigation.config import EnvironmentConfig
from att_mpc.tasks.cooperative_navigation.env import CooperativeNavigationEnv
from att_mpc.training.config import load_config
from att_mpc.training.policy import AttentionCritic, LocalActor
from att_mpc.training.runner import train
from att_mpc.training.sac import AttentionSAC, MAX_LOG_ALPHA, MIN_LOG_ALPHA, ReplayBuffer
from robot_rl.tasks.formation_navigation.env import FormationPyBulletEnv


class PredictiveFilterTests(unittest.TestCase):
    def setUp(self):
        self.filter = PredictiveFilter(dt=0.1, horizon=10, max_speed=1.0, max_yaw_rate=0.75,
                                       iterations=30, team_distance=0.7, obstacle_radius=0.4,
                                       arena=(10, 10))

    def test_derivatives(self):
        state = np.array([1.0, 2.0, -0.3])
        actions = np.tile([0.3, 0.25], 10)
        nominal = np.array([0.4, 0.2])
        points = np.array([[2.1, 2.3], [1.3, 3.0], [1.6, 1.8]])
        _, gradient = self.filter._objective(actions, state, nominal, points)
        numerical = approx_fprime(actions, lambda u: self.filter._objective(u, state, nominal, points)[0])
        np.testing.assert_allclose(gradient, numerical, atol=1e-5)
        numerical = approx_fprime(actions, lambda u: self.filter._arena_slack(u, state))
        np.testing.assert_allclose(self.filter._arena_jacobian(actions, state), numerical, atol=1e-6)

    def test_nearby_obstacle_reduces_forward_command(self):
        state = np.zeros(3)
        nominal = np.array([0.75, 0.0])
        neighbors = np.array([[0.0, 3.0], [0.0, -3.0]])
        clear = self.filter.solve(state, nominal, neighbors, None)
        self.filter.reset()
        blocked = self.filter.solve(state, nominal, neighbors, np.array([0.46, 0.0]))
        self.assertTrue(clear.success and blocked.success)
        np.testing.assert_allclose(clear.command, nominal, atol=1e-4)
        self.assertLess(blocked.command[0], nominal[0] - 0.1)

    def test_wall_buffer_permits_retreat_without_allowing_further_penetration(self):
        # 0.29 m from the wall: the 0.4 m model buffer cannot be restored in
        # one 0.1 s step even at the 1 m/s control limit.
        neighbors = np.array([[2.0, 4.0], [2.0, -4.0]])
        nominal = np.array([0.7, 0.0])
        inward = self.filter.solve(np.array([9.71, 0.0, np.pi]), nominal, neighbors, None)
        self.filter.reset()
        outward = self.filter.solve(np.array([9.71, 0.0, 0.0]), nominal, neighbors, None)
        self.assertTrue(inward.success and outward.success)
        self.assertGreater(inward.command[0], 0.6)
        self.assertLess(outward.command[0], 1e-5)


class IntegrationTests(unittest.TestCase):
    def test_three_leaders_match_affine_rl_scene_and_metrics_in_both_stages(self):
        for stage, obstacle_count in ((1, 0), (2, 23)):
            with self.subTest(stage=stage):
                settings = EnvironmentConfig(stage=stage, map="car-like-random", followers=False)
                env = CooperativeNavigationEnv(settings)
                affine = FormationPyBulletEnv(enable_obstacles=(stage == 2), obstacle_map=settings.map,
                                              enable_followers=False)
                try:
                    observation, _ = env.reset(seed=1000)
                    affine.reset(seed=1000)
                    self.assertEqual(env.num_robots, 3)
                    self.assertEqual(len(env.world.robot_ids), 3)
                    self.assertEqual(len(env.filters), 3)
                    self.assertEqual(len(env.world.obstacle_ids), obstacle_count)
                    self.assertEqual(env.world.obstacles, affine.world.obstacles)
                    np.testing.assert_allclose(env.goal, affine.goal_position)
                    np.testing.assert_allclose(env.world.robot_states()[0], affine.world.robot_states()[0])
                    self.assertTrue(env.observation_space.contains(observation))
                    self.assertEqual(env.action_space.shape, (3, 2))
                    for i, neighbors in enumerate(env.neighbors):
                        self.assertEqual(set(neighbors), set(range(3)) - {i})

                    _, reward, _, _, info = env.step(np.zeros((3, 2), dtype=np.float32))
                    measured = affine._measure_formation(env.world.robot_states()[0])
                    self.assertTrue(np.isfinite(reward))
                    self.assertEqual(info["agent_rewards"].shape, (3,))
                    self.assertEqual(info["formation_error"], measured.tracking_error)
                    self.assertAlmostEqual(info["shape_error"], measured.shape_error)
                    self.assertAlmostEqual(info["goal_distance"], measured.goal_distance)
                finally:
                    env.close()
                    affine.close()

    def test_reset_observation_and_executed_action(self):
        env = CooperativeNavigationEnv(EnvironmentConfig(stage=1, max_steps=3, mpc=False))
        try:
            observation, _ = env.reset(seed=19)
            self.assertTrue(env.observation_space.contains(observation))
            action = np.tile([0.6, 0.35], (7, 1)).astype(np.float32)
            before = env.world.robot_states()[2].copy()
            for _ in range(3):
                observation, _, terminated, truncated, info = env.step(action)
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertTrue(np.all(env.world.robot_states()[2] - before > 0))
            np.testing.assert_allclose(observation["state"][:, -2:], action)
            self.assertEqual(info["agent_rewards"].shape, (7,))
            self.assertEqual(info["reason"], "Timeout")
            restarted, _ = env.reset(seed=19)
            np.testing.assert_allclose(restarted["state"][:, -2:], 0.0)
        finally:
            env.close()

    def test_replay_preserves_agent_order_and_terminal_flag(self):
        obs = {"state": np.arange(7, dtype=np.float32)[:, None], "lidar": np.zeros((7, 40), np.float32)}
        action = np.repeat(obs["state"], 2, axis=1)
        buffer = ReplayBuffer(1, seed=3)
        buffer.add(obs, action, obs["state"][:, 0], obs, True)
        state, _, replay_action, reward, _, _, terminated = buffer.sample(2, "cpu")
        torch.testing.assert_close(state[:, :, 0], reward)
        torch.testing.assert_close(replay_action[:, :, 0], reward)
        torch.testing.assert_close(terminated, torch.ones(2))

    def test_actor_local_and_attention_critic_joint(self):
        state = torch.zeros(2, 7, 13)
        scan = torch.zeros(2, 7, 40)
        actor = LocalActor(13, 40).eval()
        critic = AttentionCritic(13, 40, 7).eval()
        with torch.no_grad():
            action, _ = actor(state, scan, deterministic=True)
            state[:, 1] = 1.0
            next_action, _ = actor(state, scan, deterministic=True)
            torch.testing.assert_close(action[:, 0], next_action[:, 0])
            q1, q2 = critic(state, scan, next_action)
            repeated, _ = actor(state[:1].expand(32, -1, -1), scan[:1].expand(32, -1, -1))
        self.assertEqual(q1.shape, (2, 7))
        self.assertTrue(q2.isfinite().all())
        self.assertTrue((repeated.std(dim=0) > 0.01).all())

    def test_alpha_stays_bounded_under_large_negative_rewards(self):
        sac = AttentionSAC(3, 13, 40, "cpu", learning_rate=0.05, gamma=0.99, tau=0.001, reward_scale=2.0)
        buffer = ReplayBuffer(32, seed=0)
        obs = {"state": np.zeros((3, 13), np.float32), "lidar": np.ones((3, 40), np.float32)}
        action = np.tile(np.array([1.0, -1.0], np.float32), (3, 1))
        for _ in range(16):
            buffer.add(obs, action, np.full(3, -7000.0, np.float32), obs, True)
        for _ in range(25):
            logs = sac.update(buffer, 8)
        self.assertTrue(all(np.isfinite(v) for v in logs.values()))
        self.assertLessEqual(logs["alpha"], float(np.exp(MAX_LOG_ALPHA)) + 1e-6)
        self.assertGreaterEqual(logs["alpha"], float(np.exp(MIN_LOG_ALPHA)) - 1e-6)

    def test_parallel_env_training_preserves_exact_step_and_update_counts(self):
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs/experiments/att_mpc.yaml")
        config["environment"].update(stage=1, followers=False, mpc=False, max_steps=5)
        config["training"].update(timesteps=10, warmup_steps=4, num_envs=2, update_every=1,
                                  device="cpu", output_dir=None)
        config["sac"].update(batch_size=4, replay_size=32)
        summary = train(config, root)
        self.assertEqual(summary["steps"], 10)
        self.assertEqual(summary["updates"], 6)
        self.assertGreaterEqual(summary["episodes"], 2)


if __name__ == "__main__":
    unittest.main()
