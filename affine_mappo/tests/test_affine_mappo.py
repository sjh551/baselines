import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pybullet as p
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _project  # noqa: F401

from affine_mappo.env import make_env
from affine_mappo.evaluation import evaluate_episode, summarize_parking
from affine_mappo.networks import (CentralCritic, SharedActor, squashed_entropy, squashed_log_prob, tensor_obs)
from affine_mappo.routing import follower_routes
from affine_mappo.training import clipped_actor_loss, exploration_metrics, team_gae
from robot_rl.tasks.formation_navigation.config import EnvironmentConfig
from robot_rl.tasks.formation_navigation.env import FormationPyBulletEnv


class MAPPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(3)

    def test_shortest_routes_and_tie_break(self):
        edges = ((0, 3), (1, 3), (3, 4), (4, 5), (2, 6), (6, 5))
        found = {route.follower: (route.leader, route.path) for route in follower_routes(7, 3, edges)}
        self.assertEqual(found, {3: (0, (3, 0)), 4: (0, (4, 3, 0)), 5: (2, (5, 6, 2)), 6: (2, (6, 2))})
        with self.assertRaises(ValueError):
            follower_routes(4, 3, ())

    def test_physics_reward_and_episode_frame(self):
        cfg = EnvironmentConfig(stage=2, map="car-like-random", follower_control="distributed")
        env = make_env(cfg)
        native = FormationPyBulletEnv(**cfg.env_kwargs())
        try:
            obs, _ = env.reset(seed=1000)
            native.reset(seed=1000)
            origin = env.encoder.origin.copy()
            frame = env.encoder.frame.copy()
            native._frame = frame
            native._heading = env._heading
            native._action_frame = lambda center: frame
            env._virtual_goal = None
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(obs["robot_lidar"].shape, (7, 180))
            self.assertEqual(obs["follower_mask"].sum(), 4)
            for route in env.follower_routes:
                slot = np.flatnonzero(env.encoder.group_indices[route.leader] == route.follower).item()
                np.testing.assert_array_equal(obs["follower_lidar"][route.leader, slot],
                                              obs["robot_lidar"][route.follower])
            direction = env.goal_position - origin
            np.testing.assert_allclose(frame[0], direction / np.linalg.norm(direction))
            np.testing.assert_allclose(env.goal_position, native.goal_position)
            self.assertEqual(env.world.obstacles, native.world.obstacles)
            command = np.array([0.4, 0.3, 0.2, -0.1, 0.1, 0.5], dtype=np.float32)
            for _ in range(4):
                new_obs, reward, terminated, truncated, info = env.step(command)
                _, expected, term, trunc, native_info = native.step(command)
                self.assertEqual((reward, terminated, truncated), (expected, term, trunc))
                self.assertEqual(info["reward_terms"], native_info["reward_terms"])
                np.testing.assert_array_equal(env.world.robot_states()[0], native.world.robot_states()[0])
                np.testing.assert_array_equal(env.encoder.frame, frame)
                position = (env.world.robot_states()[0] - origin) @ frame.T / env.formation.scale
                np.testing.assert_allclose(new_obs["robots"][:, :2], position, atol=1e-6)
        finally:
            env.close()
            native.close()

    def test_fixed_velocity_conversion_terminal_offsets_and_history(self):
        action = np.tile([0.3, -0.4], 3).astype(np.float32)
        for followers in (False, True):
            with self.subTest(followers=followers):
                env = make_env(EnvironmentConfig(stage=1, followers=followers, follower_control="distributed"))
                try:
                    obs, _ = env.reset(seed=1000)
                    np.testing.assert_array_equal(obs["local"][:, -2:], 0)
                    offsets = env.formation.nominal[:env.num_robots]
                    centered = offsets - offsets.mean(axis=0)
                    np.testing.assert_allclose(obs["local"][:, 11:13] - obs["local"][:, 9:11],
                                               centered[:3] / env.course.half_extents, atol=1e-6)
                    with patch.object(env.world, "command_robots", wraps=env.world.command_robots) as send:
                        after, *_ = env.step(action)
                    np.testing.assert_allclose(send.call_args_list[0].args[1],
                                               action.reshape(3, 2) @ env.encoder.frame)
                    np.testing.assert_array_equal(after["local"][:, -2:], action.reshape(3, 2))
                    positions, velocities, yaw, rate = env.world.robot_states()
                    desired = env.goal_position + centered @ env.encoder.frame
                    near = env.encoder.encode((desired - 1e-4 * env.encoder.frame[0], velocities, yaw, rate))
                    past = env.encoder.encode((desired + 1e-4 * env.encoder.frame[0], velocities, yaw, rate))
                    np.testing.assert_allclose(near["local"][:, 11:13], -past["local"][:, 11:13], atol=1e-8)
                    self.assertLess(np.max(np.abs(near["local"] - past["local"])), 2e-4)
                    np.testing.assert_array_equal(env._action_frame(desired.mean(axis=0)), env.encoder.frame)
                    np.testing.assert_array_equal(env._action_frame(env._virtual_goal), env.encoder.frame)
                    np.testing.assert_array_equal(env.reset(seed=17)[0]["local"][:, -2:], 0)
                finally:
                    env.close()

    def test_state_dependent_std_and_squashed_entropy_gradients(self):
        actor = SharedActor()
        own = torch.randn(3, 64)
        peers = torch.randn(3, 2, 4)
        messages = torch.randn(3, 3, 64)
        dist = actor.local_distribution(own, peers, messages)
        self.assertFalse(torch.allclose(dist.scale[0], dist.scale[1]))
        self.assertTrue(((dist.scale >= 0.03) & (dist.scale <= 1)).all())
        torch.manual_seed(41)
        entropy = squashed_entropy(dist)
        torch.manual_seed(41)
        torch.testing.assert_close(entropy, -squashed_log_prob(dist, dist.rsample()).mean())
        entropy.backward()
        for head in (actor.mean_head, actor.log_std_head):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.norm().item(), 0.0)
        for bias, expected in ((100, 1.0), (-100, 0.03)):
            with torch.no_grad():
                actor.log_std_head.bias.fill_(bias)
            scale = actor.local_distribution(own, peers, messages).scale
            torch.testing.assert_close(scale, torch.full_like(scale, expected))
        gaussian_shape = (1, 4, 3, 2)
        means = np.broadcast_to([0.0, 8.0], gaussian_shape)
        stats = exploration_metrics(np.array([[1.9, 2.0, 4.0, 8.0]]), means, np.full(gaussian_shape, 0.4))
        for label in ("0_to_2m", "2_to_4m", "4_to_8m", "8m_plus"):
            self.assertEqual(stats[f"exploration/{label}/samples"], 1)
            self.assertAlmostEqual(stats[f"exploration/{label}/latent_std_x"], 0.4)
            self.assertGreater(stats[f"exploration/{label}/action_std_x"], 0.3)
            self.assertLess(stats[f"exploration/{label}/action_std_y"], 1e-4)

    def test_parking_probe_continues_real_physics_past_time_limit(self):
        env = make_env(EnvironmentConfig(stage=1, followers=False, max_steps=5))
        original_reset = env.reset

        def parked_reset(*, seed):
            original_reset(seed=seed)
            client = env.physics_client_id
            shift = env.goal_position - env.world.robot_states()[0].mean(axis=0)
            for robot in env.world.robots:
                xyz, orientation = p.getBasePositionAndOrientation(robot.body, physicsClientId=client)
                p.resetBasePositionAndOrientation(robot.body, (*(xyz[:2] + shift), xyz[2]), orientation,
                                                  physicsClientId=client)
                p.resetBaseVelocity(robot.body, [0, 0, 0], [0, 0, 0], physicsClientId=client)
            return env.encoder.encode(env.world.robot_states()), {}

        class Policy:
            drive_away = False

            def predict(self, obs, deterministic):
                speed = 0.8 if self.drive_away and env._steps >= env._hold_required else 0.0
                return np.tile([speed, 0], 3), None

        try:
            env.reset = parked_reset
            policy = Policy()
            standard = evaluate_episode(env, policy, 1000)
            self.assertTrue(standard["success"])
            self.assertEqual(env._steps, 5)
            stopped = evaluate_episode(env, policy, 1000, sustained_parking=True)
            self.assertTrue(stopped["parking"]["success"])
            self.assertEqual(stopped["parking"]["steps"], 50)
            self.assertEqual(env._steps, 55)
            policy.drive_away = True
            moved = evaluate_episode(env, policy, 1001, sustained_parking=True)
            self.assertTrue(moved["success"])
            self.assertFalse(moved["parking"]["success"])
            self.assertGreater(moved["parking"]["max_speed_mps"], env._stop_speed)
            self.assertEqual(summarize_parking([stopped, moved])["sustained_parking_rate"], 0.5)
        finally:
            env.close()

    def test_distributed_actor_matches_batch_and_privileged_input_isolated(self):
        env = make_env(EnvironmentConfig(follower_control="distributed"))
        try:
            data = tensor_obs(env.reset(seed=1)[0], "cpu")
        finally:
            env.close()
        actor, critic = SharedActor(), CentralCritic()
        self.assertIsNot(actor.lidar, critic.lidar)
        with torch.no_grad():
            batched = actor(data).mean
            own = [actor.encode_local(data["local"][i], data["lidar"][i]) for i in range(3)]
            messages = torch.stack([actor.message(own[i], data["followers"][i], data["follower_lidar"][i],
                                                  data["follower_mask"][i]) for i in range(3)])
            independent = torch.stack([actor.local_distribution(own[i], data["peers"][i], messages).mean
                                       for i in range(3)])
            torch.testing.assert_close(independent, batched)
            for name in ("robots", "robot_lidar", "team"):
                data[name] = torch.zeros_like(data[name])
            torch.testing.assert_close(actor(data).mean, batched)

    def test_variable_and_empty_groups_and_circular_convolution(self):
        actor = SharedActor()
        own = torch.randn(3, 64)
        for count in (0, 1, 4, 8):
            packets = torch.randn(3, count, 6)
            scans = torch.rand(3, count, 180)
            mask = torch.zeros((3, count), dtype=torch.bool)
            mask[1, :1] = True
            mask[2, :] = True
            message = actor.message(own, packets, scans, mask)
            torch.testing.assert_close(message[0], torch.zeros_like(message[0]))
            packets[~mask] = float("nan")
            scans[~mask] = float("nan")
            torch.testing.assert_close(actor.message(own, packets, scans, mask), message)
        convolution = actor.lidar.convolutions[0]
        scan = torch.rand(1, 1, 180)
        torch.testing.assert_close(convolution(scan.roll(3, -1)), convolution(scan).roll(1, -1))

    def test_team_gae_bootstrap_and_per_leader_clipping(self):
        result = team_gae(np.array([[1.], [4.], [10.]]), np.zeros((3, 1)), np.array([[0.], [2.], [0.]]),
                          np.array([[False], [True], [True]]), 0.5, lam=1.0)
        np.testing.assert_allclose(result[:, 0], [3.5, 5.0, 10.0])
        new = torch.tensor([[1.5, 1.0, 0.7]]).log()
        loss = clipped_actor_loss(new, torch.zeros_like(new), torch.ones(1), 0.1)
        self.assertAlmostEqual(loss.item(), -(1.1 + 1.0 + 0.7) / 3, places=6)


if __name__ == "__main__":
    unittest.main()
