"""Use a fixed task frame for the original formation dynamics."""
from robot_rl.tasks.formation_navigation.env import FormationPyBulletEnv

from .observations import ObservationEncoder


class MAPPOEnv(FormationPyBulletEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        try:
            self.encoder = ObservationEncoder(self)
        except Exception:
            self.close()
            raise
        self.observation_space = self.encoder.space
        self.follower_routes = self.encoder.routes

    def reset(self, *, seed=None, options=None):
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


def make_env(environment, practice=0.0, render_mode=None):
    if environment.followers and environment.follower_control != "distributed":
        raise ValueError("MAPPO with followers requires follower_control: distributed.")
    return MAPPOEnv(render_mode=render_mode, parking_practice_probability=practice,
                    **environment.env_kwargs())
