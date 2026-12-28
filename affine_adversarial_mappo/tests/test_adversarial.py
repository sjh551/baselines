import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pybullet as p
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _project  # noqa: F401

from affine_mappo.env import make_env
from affine_mappo.evaluation import evaluate_episode
from affine_mappo.networks import CentralCritic, SharedActor
from affine_mappo.training import collect, load_policy, read_checkpoint, update
from affine_adversarial_mappo.arena import Match
from affine_adversarial_mappo.limits import Limits, Motion
from affine_adversarial_mappo.opponent import Opponent, TeamTurns, collect_opponent, update_opponent
from affine_adversarial_mappo.training import opponent_state, save
from robot_rl.tasks.formation_navigation.config import EnvironmentConfig
from robot_rl.training.config import PPOConfig
from stable_baselines3.common.vec_env import DummyVecEnv


TASK = EnvironmentConfig(stage=2, map="car-like", followers=False, follower_control="distributed")


def weights(module):
    return torch.cat([v.detach().flatten() for v in module.parameters()]).clone()


class AdversarialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def match(self, mode="learned", task=TASK, limits=Limits()):
        env = Match(task, limits, mode)
        self.addCleanup(env.close)
        return env

    def test_motion_limits_and_braking(self):
        for key, x in [("max_speed", 1.), ("half_width", -1.), ("travel_budget", 100),
                       ("sensing_range", 8), ("max_acceleration", float("nan"))]:
            with self.assertRaises(ValueError):
                Limits(**{key: x})
        cfg = Limits()
        motion = Motion(cfg)
        dt = 1 / 240
        for command in (1., -1., 1.):
            for _ in range(2400):
                old = motion.speed
                motion.advance(command, dt)
                self.assertLessEqual(abs(motion.speed - old), cfg.max_acceleration * dt + 1e-10)
                self.assertLessEqual(abs(motion.speed), cfg.max_speed)
                self.assertLessEqual(abs(motion.offset), cfg.half_width + 1e-10)
                self.assertLessEqual(motion.travel, cfg.travel_budget + 1e-10)
        self.assertAlmostEqual(motion.travel, cfg.travel_budget)
        self.assertAlmostEqual(motion.speed, 0.)

    def test_clean_is_original(self):
        task = EnvironmentConfig(map="car-like-random", followers=True, follower_control="distributed")
        match = self.match("clean", task)
        base = make_env(task)
        self.addCleanup(base.close)
        obs, _ = match.reset(seed=1002)
        original, _ = base.reset(seed=1002)
        for key, value in original.items():
            np.testing.assert_array_equal(value, obs[key])
        action = np.linspace(-0.4, 0.5, 6, dtype=np.float32)
        obs, *out = match.step(np.r_[action, 1.])
        original, *ref = base.step(action)
        self.assertEqual(out[:3], ref[:3])
        for key, value in original.items():
            np.testing.assert_allclose(value, obs[key], atol=1e-6)
        self.assertIsNone(match.world.body)

    def test_sensor_geometry_and_modes(self):
        match = self.match()
        clean = self.match("clean")
        original, _ = clean.reset(seed=1001)
        obs, _ = match.reset(seed=1001)
        self.assertTrue(match.observation_space.contains(obs))
        self.assertTrue(np.any(obs["lidar"] < original["lidar"]))
        self.assertEqual(obs["opponent"][-1], 1.)
        w = match.world
        start = w.position.copy()
        for _ in range(10):
            obs, *_ = match.step(np.r_[np.zeros(6), 1.])
        dx = (w.position - start) @ match.env.encoder.frame.T
        self.assertAlmostEqual(dx[0], 0.)
        self.assertGreater(dx[1], 0.2)
        xy = p.getBasePositionAndOrientation(w.body, physicsClientId=w.client_id)[0][:2]
        np.testing.assert_allclose(xy, w.position)
        distances, _ = w.obstacle_barriers(w.position[None])
        self.assertAlmostEqual(distances.min(), -match.cfg.radius)
        self.assertEqual(w.point_clearances(w.position[None])[0], 0)
        for mode in ("static", "random"):
            other = self.match(mode)
            other.reset(seed=1001)
            np.testing.assert_array_equal(other.world.position, start)
            other.step(np.ones(7))
            self.assertEqual(other.world.motion.travel == 0., mode == "static")

    def test_inactive_and_forced_contact(self):
        match = self.match(limits=Limits(sensing_range=1.))
        obs, _ = match.reset(seed=1001)
        self.assertFalse(obs["opponent"][-1])
        np.testing.assert_array_equal(obs["opponent"][3:], 0.)
        _, _, _, _, info = match.step(np.ones(7))
        self.assertEqual(info["opponent_reward"], 0.)
        self.assertEqual(match.world.motion.travel, 0.)
        match = self.match()
        match.reset(seed=1001)
        w = match.world
        xy = w.robot_states()[0][0] + match.env.encoder.frame[0] * 0.55
        p.resetBasePositionAndOrientation(w.body, (*xy, 0.5), (0, 0, 0, 1), physicsClientId=w.client_id)
        w.world._circle_centers[-1] = xy
        _, _, terminated, _, info = match.step(np.zeros(7))
        self.assertTrue(terminated)
        self.assertEqual(info["reason"], "Crash_Obstacle")
        self.assertTrue(info["obstacle_hit"])
        self.assertGreater(info["opponent_reward"], 2.)

    def test_follower_control_clock(self):
        cfg = EnvironmentConfig(map="car-like", followers=True, follower_control="distributed", cbf_qp=True)
        match = self.match(task=cfg)
        obs, _ = match.reset(seed=1002)
        self.assertEqual(obs["robot_lidar"].shape, (7, 180))
        self.assertTrue(match.active)
        control = match.env._follower_control
        with patch.object(control, "velocities", wraps=control.velocities) as mock:
            _, _, _, _, info = match.step(np.r_[np.zeros(6), 1.])
            self.assertEqual(mock.call_count, 6)
            self.assertFalse(info["cbf_solver_failed"])
        self.assertGreater(match.world.motion.travel, 0.)

    def test_controlled_parking_window(self):
        match = self.match()
        base = make_env(TASK)
        self.addCleanup(base.close)

        def place(env):
            w = env.world
            shift = env.goal_position - w.robot_states()[0].mean(axis=0)
            for robot in w.robots:
                base, quat = p.getBasePositionAndOrientation(robot.body, physicsClientId=w.client_id)
                p.resetBasePositionAndOrientation(robot.body, (*(base[:2] + shift), base[2]), quat,
                                                  physicsClientId=w.client_id)
                p.resetBaseVelocity(robot.body, (0, 0, 0), (0, 0, 0), physicsClientId=w.client_id)

        def probe(env, seed):
            reset = env.reset

            def parked_reset(*, seed):
                reset(seed=seed)
                place(env.unwrapped)
                states = env.unwrapped.world.robot_states()
                obs = env.unwrapped.encoder.encode(states)
                return (env._extend(obs, states) if env is match else obs), {}

            class Idle:
                def predict(self, obs, deterministic):
                    return np.zeros(env.action_space.shape), None

            with patch.object(env, "reset", parked_reset):
                return evaluate_episode(env, Idle(), seed, sustained_parking=True)["parking"]

        # Even zero wheel commands can produce a transient after repositioning.
        # Compare the actual speed and verdict to the reference on the same map.
        for seed in (1000, 1002):
            expected, actual = probe(base, seed), probe(match, seed)
            self.assertEqual(actual["steps"], 50)
            self.assertEqual(actual["success"], expected["success"])
            self.assertAlmostEqual(actual["max_speed_mps"], expected["max_speed_mps"], places=5)

    def test_alternation_and_no_contact_skip(self):
        torch.manual_seed(2)
        cfg = Limits()
        ppo = PPOConfig(batch_size=4, n_epochs=1)
        vec = DummyVecEnv([lambda: Match(TASK, cfg, "learned")])
        self.addCleanup(vec.close)
        vec.seed(1000)
        obs = vec.reset()
        team, critic, adv = SharedActor(), CentralCritic(), Opponent()
        opt = torch.optim.Adam([*team.parameters(), *critic.parameters()], lr=1e-4)
        adv_opt = torch.optim.Adam(adv.parameters(), lr=1e-4)
        old_adv, old_team = weights(adv), weights(team)
        turns = TeamTurns(vec, obs, adv, "cpu")
        obs, batch, _, _ = collect(turns, obs, team, critic, 6, "cpu", ppo.gamma)
        update(team, critic, opt, batch, ppo, ppo.ent_coef, "cpu")
        self.assertTrue(torch.equal(old_adv, weights(adv)))
        self.assertFalse(torch.equal(old_team, weights(team)))
        old_team = weights(team)
        obs, batch, _, _ = collect_opponent(vec, obs, team, adv, 6, "cpu", ppo.gamma)
        logs = update_opponent(adv, adv_opt, batch, ppo, cfg)
        self.assertGreater(logs["actor_grad"], 0)
        self.assertGreater(logs["critic_grad"], 0)
        self.assertTrue(torch.equal(old_team, weights(team)))
        self.assertFalse(torch.equal(old_adv, weights(adv)))
        old_adv = weights(adv)
        logs = update_opponent(adv, adv_opt, tuple(t[:0] for t in batch), ppo, cfg)
        self.assertEqual(logs["updated"], 0)
        self.assertTrue(torch.equal(old_adv, weights(adv)))

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "joint.pt"
            save(path, team, critic, opt, adv, adv_opt, vec, 12, 2, cfg)
            self.assertTrue(torch.equal(weights(load_policy(path, "cpu").actor), old_team))
            state = opponent_state(read_checkpoint(path))
            restored = Opponent()
            restored.load_state_dict(state["model"])
            self.assertTrue(torch.equal(weights(restored), old_adv))
            self.assertTrue(state["optimizer"]["state"])
            self.assertEqual(state["iteration"], 2)


if __name__ == "__main__":
    unittest.main()
