"""Fixed-frame robot measurements and routed follower packets."""
import numpy as np
from gymnasium import spaces

from .routing import follower_routes


RAYS = 180
LIDAR_RANGE = 7.0
LEGACY_LOCAL_DIM = 11
LOCAL_DIM = LEGACY_LOCAL_DIM + 4
FOLLOWER_DIM = 6
ROBOT_DIM = 11
TEAM_DIM = 5


class ObservationEncoder:
    def __init__(self, env):
        self.env = env
        self.origin = None
        n, leaders = env.num_robots, env.n_leaders
        self.nominal = env.formation.nominal[:n] / env.formation.scale
        offsets = env.formation.nominal[:n]
        self.terminal_offsets = offsets[:leaders] - offsets.mean(axis=0)
        # Canonical peer/message order comes from the nominal geometry.
        order = np.lexsort((self.nominal[:leaders, 1], self.nominal[:leaders, 0]))
        self.peer_indices = np.stack([order[order != i] for i in range(leaders)])
        self.routes = follower_routes(n, leaders, env._active_edges)
        groups = [tuple(route.follower for route in self.routes if route.leader == i)
                  for i in range(leaders)]
        self.group_size = max(map(len, groups))
        self.group_indices = np.zeros((leaders, self.group_size), dtype=int)
        self.group_mask = np.zeros((leaders, self.group_size), dtype=bool)
        for i, group in enumerate(groups):
            self.group_indices[i, :len(group)] = group
            self.group_mask[i, :len(group)] = True
        angles = np.linspace(-np.pi, np.pi, RAYS, endpoint=False)
        self.rays = np.column_stack((np.cos(angles), np.sin(angles))) * LIDAR_RANGE

        def real(shape):
            return spaces.Box(-np.inf, np.inf, shape, dtype=np.float32)

        def scan(shape):
            return spaces.Box(0, 1, shape, dtype=np.float32)

        self.space = spaces.Dict({
            "local": real((leaders, LOCAL_DIM)),
            "lidar": scan((leaders, RAYS)),
            "peers": real((leaders, leaders - 1, 4)),
            "followers": real((leaders, self.group_size, FOLLOWER_DIM)),
            "follower_lidar": scan((leaders, self.group_size, RAYS)),
            "follower_mask": spaces.Box(0, 1, (leaders, self.group_size), dtype=np.bool_),
            "robots": real((n, ROBOT_DIM)),
            "robot_lidar": scan((n, RAYS)),
            "team": real((TEAM_DIM,)),
            "goal_distance_m": spaces.Box(0, np.inf, (1,), dtype=np.float32),
        })

    def start_episode(self, positions):
        self.origin = positions.mean(axis=0)
        direction = self.env._goal - self.origin
        distance = np.linalg.norm(direction)
        forward = direction / distance if distance > 1e-9 else self.env._frame[0]
        self.frame = np.array([forward, [-forward[1], forward[0]]])
        self.heading = np.arctan2(forward[1], forward[0])
        self.target = direction @ self.frame.T
        self.world_rays = self.rays @ self.frame

    def scan(self, positions):
        origins = np.repeat(positions, RAYS, axis=0)
        endpoints = origins + np.tile(self.world_rays, (len(positions), 1))
        height = np.full(len(origins), 0.32)
        return self.env.world.ray_fractions(np.column_stack((origins, height)),
                                            np.column_stack((endpoints, height))).reshape(-1, RAYS)

    def encode(self, states):
        positions, velocities, yaws, yaw_rates = states
        env = self.env
        scale = env.formation.scale
        n = env.n_leaders
        task_positions = (positions - self.origin) @ self.frame.T
        position = task_positions / scale
        velocity = velocities @ self.frame.T / env.task.leader_speed
        attitude = np.column_stack((np.sin(yaws - self.heading), np.cos(yaws - self.heading), yaw_rates))
        state = np.column_stack((position, velocity, attitude, self.nominal))
        to_goal = self.target - task_positions[:n]
        local = np.column_stack((state[:n], to_goal / env.course.half_extents,
                                 (to_goal + self.terminal_offsets) / env.course.half_extents,
                                 env._previous_action.reshape(n, 2)))
        rel_p = position[self.peer_indices] - position[:n, None]
        rel_v = velocity[self.peer_indices] - velocity[:n, None]
        peers = np.concatenate((rel_p, rel_v), axis=-1)
        scans = self.scan(positions)

        # Ideal synchronous delivery along the precomputed routes. Each group
        # contains only the assigned followers' packets (nominal, p, v, scan).
        group = self.group_indices
        follower = np.concatenate((self.nominal[group], position[group] - position[:n, None],
                                   velocity[group] - velocity[:n, None]), axis=-1)
        follower = np.where(self.group_mask[..., None], follower, 0)
        follower_scan = np.where(self.group_mask[..., None], scans[group], 0)

        error = np.zeros_like(position)
        if env.enable_followers:
            error[n:] = position[n:] - env.formation.follower_map @ position[:n]
        measured = env._measure_formation(positions)
        team = np.r_[self.target / env.course.half_extents, measured.tracking_error / scale,
                     measured.shape_error / scale, measured.triangle_error / scale]
        return {
            "local": local.astype(np.float32), "lidar": scans[:n].astype(np.float32),
            "peers": peers.astype(np.float32), "followers": follower.astype(np.float32),
            "follower_lidar": follower_scan.astype(np.float32), "follower_mask": self.group_mask.copy(),
            "robots": np.column_stack((state, error)).astype(np.float32),
            "robot_lidar": scans.astype(np.float32), "team": team.astype(np.float32),
            "goal_distance_m": np.array([measured.goal_distance], dtype=np.float32),
        }
