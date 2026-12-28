import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _project
from affine_null_mappo.env import make_env
from affine_null_mappo.control import ordered_formation, minimum_covers, basis, project
from affine_null_mappo.networks import SharedActor, tensor_obs, squashed_log_prob
from robot_rl.controllers.formation import AffineFormation
from robot_rl.controllers.safety_qp import LeaderSafetyQP
from robot_rl.tasks.formation_navigation.config import EnvironmentConfig


class TestNull(unittest.TestCase):
    def test_curriculum_start(self):
        for ids in minimum_covers(AffineFormation()):
            starts = []
            for enabled in (False, True):
                cfg = EnvironmentConfig(stage=1, followers=enabled, follower_control="distributed",
                                        neighbor_velocity="command")
                env = make_env(cfg, leader_indices=ids)
                try:
                    nominal = env.formation.nominal.copy()
                    for seed in (0, 42):
                        obs, _ = env.reset(seed=seed)
                        pos = env.world.robot_states()[0]
                        self.assertEqual(len(pos), 7 if enabled else 4)
                        self.assertLess(env._measure_formation(pos).shape_error, 1e-5)
                        np.testing.assert_array_equal(env.formation.nominal, nominal)
                        np.testing.assert_allclose(obs["local"][:, 7:9], nominal[:4]/env.formation.scale, atol=1e-6)
                    starts.append(pos.mean(axis=0))
                finally:
                    env.close()
            np.testing.assert_allclose(*starts, atol=1e-5)

    def test_message_transfer(self):
        torch.set_num_threads(1)
        env = make_env(EnvironmentConfig(stage=2, followers=True, follower_control="distributed",
                                         neighbor_velocity="command"))
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=1000)
        actor = SharedActor()
        inputs = tensor_obs(obs, "cpu")
        empty = dict(inputs, follower_mask=torch.zeros_like(inputs["follower_mask"]))
        full = actor(inputs)
        torch.testing.assert_close(full.mean, actor(empty).mean, rtol=0, atol=0)
        torch.testing.assert_close(full.stddev, actor(empty).stddev, rtol=0, atol=0)
        full.mean.sum().backward()
        self.assertGreater(actor.value.weight.grad.norm().item(), 0)

    def test_cover(self):
        covers = minimum_covers(AffineFormation())
        self.assertEqual(covers, [(0, 1, 4, 5), (0, 2, 3, 6)])
        with self.assertRaises(ValueError):
            ordered_formation((0, 1, 2, 3))
        for ids in covers:
            f, _ = ordered_formation(ids)
            N = basis(f.nominal)
            np.testing.assert_allclose(np.kron(f.follower_map, np.eye(2)) @ N[:8], N[8:], atol=1e-12)

    def test_varying_count(self):
        torch.set_num_threads(1)
        actor = SharedActor()
        for count, qp, followers in [(4, True, True), (5, False, True), (6, True, True), (4, False, False)]:
            cfg = EnvironmentConfig(stage=1, followers=followers, follower_control="distributed",
                                    neighbor_velocity="command", cbf_qp=qp)
            env = make_env(cfg, leader_indices=(0, 1, 4, 5, 2, 3)[:count])
            self.addCleanup(env.close)
            obs, _ = env.reset(seed=10)
            self.assertTrue(env.observation_space.contains(obs))
            dist = actor(tensor_obs(obs, "cpu"))
            self.assertEqual(dist.mean.shape, (count, 2))
            self.assertEqual(squashed_log_prob(dist, dist.sample()).shape, (count,))
            for _ in range(3):
                obs, _, _, _, info = env.step(np.ones(2*count))
                self.assertLess(info["affine_command_residual"], 1e-12)
                self.assertFalse(info.get("cbf_solver_failed"))
                self.assertLessEqual(np.linalg.norm(env.last_leader_commands, axis=1).max(), 1.00001)
                self.assertLessEqual(info["follower_peak_command"], 1.30001)
                self.assertTrue(env.observation_space.contains(obs))

    def test_current_neighbor_commands(self):
        env = make_env(EnvironmentConfig(stage=1, follower_control="distributed", neighbor_velocity="command"))
        self.addCleanup(env.close)
        env.reset(seed=42)
        pos = env.world.robot_states()[0].astype(float)
        calls = []
        send = env.world.command_robots
        def record(start, v, *args):
            calls.append(v.copy())
            send(start, v, *args)
        env.world.command_robots = record
        proposals = np.zeros((4, 2))
        proposals[1, 1] = 1
        env.step(proposals.ravel())
        # For leaders 1,2,5,6 the single affine constraint is [4,-5,-2,3].
        expected = np.zeros_like(proposals)
        expected[:, 1] = np.array([20, 29, -10, 15]) / 54
        np.testing.assert_allclose(calls[0] @ env._frame.T, expected, atol=1e-10)
        self.assertEqual(env.last_alpha.shape, (6,))
        np.testing.assert_allclose(calls[1], env.formation.follower_map @ (calls[0] + pos[:4]) - pos[4:], atol=1e-10)

    def test_velocity_projection(self):
        cfg = EnvironmentConfig(stage=1, follower_control="distributed", neighbor_velocity="command")
        rng = np.random.default_rng(123)
        for ids in [(0, 1, 4, 5), (6, 3, 2, 0), (0, 1, 4, 5, 2)]:
            env = make_env(cfg, leader_indices=ids)
            self.addCleanup(env.close)
            env.reset(seed=8)
            k = len(ids)
            self.assertEqual(env.action_space.shape, (2*k,))
            with self.assertRaises(ValueError):
                env.step(np.zeros(6*k))
            design = np.c_[env.formation.nominal[:k], np.ones(k)]
            v = rng.uniform(-.15, .15, (k, 2)).astype(np.float32)
            expected = design @ np.linalg.lstsq(design, v, rcond=None)[0]
            obs, *_ = env.step(v.ravel())
            np.testing.assert_allclose(env.last_leader_commands @ env._frame.T, expected, atol=1e-10)
            np.testing.assert_allclose(obs["local"][:, -2:], expected, atol=1e-7)
            # A valid field must survive a second projection.
            env.step(expected.ravel())
            np.testing.assert_allclose(env.last_leader_commands @ env._frame.T, expected, atol=1e-7)

    def test_uniform_speed_scaling(self):
        cfg = EnvironmentConfig(stage=1, follower_control="distributed", neighbor_velocity="command")
        env = make_env(cfg)
        self.addCleanup(env.close)
        env.reset(seed=6)
        v = np.array([[1., 1.], [1., 1.], [-1., -1.], [-1., 1.]])
        raw = env.N @ (env.velocity_to_alpha @ v.ravel())
        norms = np.linalg.norm(raw.reshape(-1, 2), axis=1)
        scale = max(norms[:4].max()/env.task.leader_speed, norms[4:].max()/env.task.follower_speed)
        self.assertGreater(scale, 1.)
        env.step(v.ravel())
        np.testing.assert_allclose(env.N @ env.last_alpha, raw / scale, atol=1e-12)

    def test_active_barrier(self):
        f, _ = ordered_formation((0, 1, 4, 5))
        N = basis(f.nominal)
        cbf = LeaderSafetyQP(7, 1.3, .7)
        d = np.full((7, 1), 10.)
        d[-1] = .54
        ctx = cbf.context(f.nominal, np.eye(2), np.ones(2), d, np.tile([-1., 0.], (7, 1, 1)))
        a, info = project(np.array([0, 0, 0, 0, .8, 0]), N, np.zeros(14), np.ones(7), ctx, cbf)
        self.assertFalse(info["cbf_solver_failed"])
        self.assertLess((N @ a)[-2], .05)
        self.assertGreater(info["cbf_nominal_violation"], .7)


if __name__ == "__main__":
    unittest.main()
