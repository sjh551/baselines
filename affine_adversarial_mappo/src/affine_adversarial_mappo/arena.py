"""A physical moving obstacle. Only the last action belongs to the opponent."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p

from affine_mappo.env import make_env
from .limits import Motion, find_anchor

MODES = ("clean", "static", "random", "learned")
FEATURES = 8


class CrossingWorld:
    """Delegate physics to BulletWorld. Keep follower timing on the original clock."""
    def __init__(self, world, limits):
        self.world = world
        self.cfg = limits
        self.body = None

    def __getattr__(self, name):
        return getattr(self.world, name)

    def reset_scene(self, *args, **kwargs):
        self.body = None
        self.motion = Motion(self.cfg)
        self.command = 0.
        self.world.reset_scene(*args, **kwargs)

    def spawn(self, anchor, axis):
        self.anchor, self.axis = anchor, axis
        world = self.world
        shapes = world._make_shapes(p.GEOM_CYLINDER, dict(radius=self.cfg.radius, height=1.),
                                    dict(radius=self.cfg.radius, length=1.), (0.95, 0.23, 0.08, 1.))
        self.body = world._place_barrier((*anchor, 0.5), shapes)
        world.obstacle_ids.add(self.body)
        world._circle_centers = np.vstack((world._circle_centers, anchor))
        world._circle_radii = np.append(world._circle_radii, self.cfg.radius)

    @property
    def position(self):
        return self.world._circle_centers[-1]

    def advance(self, substeps, control_stride, update_control):
        if self.body is None or (self.command == 0 and self.motion.speed == 0):
            return self.world.advance(substeps, control_stride, update_control)

        def before_physics(tick):
            if update_control is not None and tick % control_stride == 0:
                update_control(tick)
            self.motion.advance(self.command, self.world.time_step)
            self.world._circle_centers[-1] = self.anchor + self.axis * self.motion.offset
            p.resetBasePositionAndOrientation(self.body, (*self.position, 0.5), (0, 0, 0, 1),
                                              physicsClientId=self.world.client_id)

        return self.world.advance(substeps, 1, before_physics)

    def hit_robot(self):
        return self.body is not None and any(
            contact[2] in self.robot_ids
            for contact in p.getContactPoints(bodyA=self.body, physicsClientId=self.client_id)
        )


class Match(gym.Wrapper):
    def __init__(self, environment, limits, mode="train", render_mode=None):
        if environment.stage != 2 or mode not in (*MODES, "train"):
            raise ValueError("Matches require stage 2 and a supported obstacle mode.")
        super().__init__(make_env(environment, render_mode=render_mode))
        self.mode, self.cfg = mode, limits
        self.task = self.env.task
        self.world = self.env.world = CrossingWorld(self.env.world, limits)
        self.action_space = spaces.Box(-1., 1., (7,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            **self.env.observation_space.spaces,
            "opponent": spaces.Box(-np.inf, np.inf, (FEATURES,), dtype=np.float32),
        })
        self._stop_speed = self.env._stop_speed

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.rng = np.random.default_rng(int(self.env.np_random.integers(2**32)))
        self.scenario = self.mode
        if self.mode == "train":
            self.scenario = "clean" if self.env.np_random.random() < self.cfg.clean_probability else "learned"
        self.active_steps = 0
        self.hit = False
        self.min_distance = np.inf
        self.random_command = 0.
        states = self.world.robot_states()
        if self.scenario != "clean":
            anchor = find_anchor(self.env, states[0], self.cfg, self.rng)
            self.world.spawn(anchor, self.env.encoder.frame[1])
            obs = self.env.encoder.encode(states)  # visible in the first scan
        return self._extend(obs, states), info

    def _extend(self, obs, states):
        # No robot IDs, goals, future actions, or global robot state in this policy.
        w, cfg = self.world, self.cfg
        features = np.zeros(FEATURES, dtype=np.float32)
        self.active = False
        if w.body is not None:
            relative = (states[0] - w.position) @ self.env.encoder.frame.T
            distances = np.linalg.norm(relative, axis=1)
            index = distances.argmin()
            self.min_distance = min(self.min_distance, float(distances[index]))
            remaining = max(0., 1. - w.motion.travel / cfg.travel_budget)
            features[:3] = [w.motion.offset / cfg.half_width, w.motion.speed / cfg.max_speed, remaining]
            if distances[index] <= cfg.sensing_range and remaining > 1e-6:
                self.active = True
                features[3:5] = relative[index] / cfg.sensing_range
                features[5:7] = states[1][index] @ self.env.encoder.frame.T / self.env.task.leader_speed
                features[7] = 1.
        obs["opponent"] = features
        return obs

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected six leader components and one finite obstacle action.")
        w = self.world
        active = self.active
        w.command = 0.
        if active:
            if self.scenario == "learned":
                w.command = float(np.clip(action[-1], -1., 1.))
            elif self.scenario == "random":
                if self.active_steps % 10 == 0:
                    self.random_command = self.rng.uniform(-1., 1.)
                w.command = self.random_command
            self.active_steps += 1
        previous = w.position.copy() if active else None
        obs, reward, terminated, truncated, info = self.env.step(action[:6])
        states = w.robot_states()
        hit = info["reason"] == "Crash_Obstacle" and w.hit_robot()
        self.hit |= hit
        # Credit only the change in nearest distance from moving the cylinder,
        # at identical final robot positions. No bonus for unrelated crashes.
        opponent_reward = 0.
        if active:
            still = np.linalg.norm(states[0] - previous, axis=1).min()
            actual = np.linalg.norm(states[0] - w.position, axis=1).min()
            opponent_reward = 5. * (still - actual) - 0.002 * w.command**2 + 3. * hit
        info.update(opponent_reward=float(opponent_reward), obstacle_hit=hit, scenario=self.scenario,
                    opponent_active=active, obstacle_travel=w.motion.travel)
        return self._extend(obs, states), reward, terminated, truncated, info

    def observe_parking(self, choose_action, steps):
        # Continue BOTH policies while preserving the original success thresholds.
        env = self.env
        if not env._needs_reset or env._goal_hold_steps < env._hold_required:
            raise RuntimeError("Parking requires a successful episode.")
        states = self.world.robot_states()
        obs = self._extend(env.encoder.encode(states), states)
        records = []
        try:
            for _ in range(steps):
                env._needs_reset = False
                obs, _, _, _, info = self.step(choose_action(obs))
                records.append(info)
                if info["reason"] in ("Crash_Team", "Crash_Obstacle", "Wall_Out"):
                    break
        finally:
            env._needs_reset = True
        return records
