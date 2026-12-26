"""Use a fixed task frame for the original formation dynamics."""
from itertools import combinations

import numpy as np
from robot_rl.tasks.formation_navigation.env import FormationPyBulletEnv

from .observations import ObservationEncoder


def valid_leader_triples(nominal):
    triples = []
    for i, j, k in combinations(range(len(nominal)), 3):
        a, b = nominal[j] - nominal[i], nominal[k] - nominal[i]
        if abs(a[0] * b[1] - a[1] * b[0]) > 1e-3:
            triples.append((i, j, k))
    return tuple(triples)


class MAPPOEnv(FormationPyBulletEnv):
    def __init__(self, *, randomize_leaders=False, leader_indices=None, **kwargs):
        super().__init__(**kwargs)
        self._base_nominal = self.formation.nominal.copy()
        self._valid_triples = valid_leader_triples(self._base_nominal)
        self._randomize_leaders = bool(randomize_leaders)
        self._leader_rng = np.random.default_rng()
        if (self._randomize_leaders or leader_indices is not None) and self.enable_followers:
            self.close()
            raise ValueError("Leader randomization or custom leader selection requires followers=False.")
        try:
            self.encoder = ObservationEncoder(self)
            if leader_indices is not None:
                self.set_leaders(leader_indices)
        except Exception:
            self.close()
            raise
        self.observation_space = self.encoder.space
        self.follower_routes = self.encoder.routes

    def set_leaders(self, indices):
        indices = tuple(int(i) for i in indices)
        n = len(self._base_nominal)
        if len(indices) != self.n_leaders or len(set(indices)) != self.n_leaders or any(i < 0 or i >= n for i in indices):
            raise ValueError(f"Expected {self.n_leaders} distinct leader indices in [0, {n - 1}], got {indices}.")
        a = self._base_nominal[indices[1]] - self._base_nominal[indices[0]]
        b = self._base_nominal[indices[2]] - self._base_nominal[indices[0]]
        if abs(a[0] * b[1] - a[1] * b[0]) <= 1e-3:
            raise ValueError(f"Leader indices {indices} are collinear.")
        perm = list(indices) + [i for i in range(n) if i not in indices]
        self.formation.nominal = self._base_nominal[perm].copy()
        if not self.enable_followers:
            leaders = self.formation.nominal[:self.n_leaders]
            self._nominal_leader_offsets = leaders - leaders.mean(axis=0)
        self.encoder = ObservationEncoder(self)
        self.follower_routes = self.encoder.routes

    def reset(self, *, seed=None, options=None):
        if self._randomize_leaders:
            if seed is not None:
                self._leader_rng = np.random.default_rng(seed)
            triple = self._valid_triples[int(self._leader_rng.integers(len(self._valid_triples)))]
            self.set_leaders(triple)
        self.encoder.origin = None
        return super().reset(seed=seed, options=options)

    def _observe(self, states):
        if self.encoder.origin is None:
            self.encoder.start_episode(states[0])
            self._frame = self.encoder.frame
            self._heading = self.encoder.heading
        self.world.draw_formation(states[0], self._active_edges)
        return self.encoder.encode(states)

    def _action_frame(self, center):
        # The parent controller converts the local velocity to world axes once.
        return self._frame

    def observe_parking(self, choose_action, steps):
        """Continue a successful episode for evaluation, until a collision or the window ends."""
        if not self._needs_reset or self._goal_hold_steps < self._hold_required:
            raise RuntimeError("The parking window requires a successful terminal state.")
        records = []
        obs = self.encoder.encode(self.world.robot_states())
        try:
            for _ in range(steps):
                self._needs_reset = False
                obs, _, _, _, info = self.step(choose_action(obs))
                records.append(info)
                if info["reason"] in ("Crash_Team", "Crash_Obstacle", "Wall_Out"):
                    break
        finally:
            self._needs_reset = True
        return records


def make_env(environment, practice=0.0, render_mode=None, randomize_leaders=False, leader_indices=None):
    if environment.followers and environment.follower_control != "distributed":
        raise ValueError("MAPPO with followers requires follower_control: distributed.")
    return MAPPOEnv(render_mode=render_mode, parking_practice_probability=practice,
                    randomize_leaders=randomize_leaders, leader_indices=leader_indices,
                    **environment.env_kwargs())
