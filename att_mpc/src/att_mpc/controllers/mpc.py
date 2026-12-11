"""Per-robot nonlinear prediction filter adapted from Dawood et al., Eq. (2)."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, minimize


@dataclass(frozen=True)
class FilterResult:
    command: np.ndarray
    success: bool


class PredictiveFilter:
    def __init__(self, *, dt, horizon, max_speed, max_yaw_rate, iterations,
                 team_distance, obstacle_radius, arena=None):
        self.dt = dt
        self.horizon = horizon
        self.iterations = iterations
        self.lower = np.array([0.0, -max_yaw_rate])
        self.upper = np.array([max_speed, max_yaw_rate])
        self.bounds = Bounds(np.tile(self.lower, horizon), np.tile(self.upper, horizon))
        self.clearance_offsets = np.array([team_distance, team_distance, obstacle_radius])
        self.arena = None if arena is None else np.asarray(arena) - obstacle_radius
        self.previous = np.zeros((horizon, 2))
        self.causal = np.tri(horizon, dtype=bool)

    def reset(self):
        self.previous.fill(0.0)

    def _predict(self, flat, state):
        controls = flat.reshape(self.horizon, 2)
        speed, rate = controls.T
        yaw = state[2] + self.dt * np.r_[0.0, np.cumsum(rate[:-1])]
        heading = np.column_stack((np.cos(yaw), np.sin(yaw)))
        positions = state[:2] + np.cumsum(self.dt * speed[:, None] * heading, axis=0)
        return positions, heading

    def _objective(self, flat, state, nominal, points):
        positions, heading = self._predict(flat, state)
        controls = flat.reshape(self.horizon, 2)
        offsets = positions[:, None, :] - points[None, :, :]
        distance = np.sqrt(np.sum(offsets**2, axis=2) + 1e-8)
        penalty = 4.0 * np.exp(-20.0 * (distance - self.clearance_offsets[:len(points)]))
        position_grad = np.sum((-20.0 * penalty / distance)[..., None] * offsets, axis=1)
        future_grad = np.cumsum(position_grad[::-1], axis=0)[::-1]
        orthogonal = np.column_stack((-heading[:, 1], heading[:, 0]))
        translation_grad = self.dt * np.sum(future_grad * heading, axis=1)
        heading_grad = self.dt * controls[:, 0] * np.sum(future_grad * orthogonal, axis=1)
        turn_grad = self.dt * (np.cumsum(heading_grad[::-1])[::-1] - heading_grad)
        grad = np.column_stack((translation_grad, turn_grad))
        first_error = controls[0] - nominal
        grad[0] += 20.0 * first_error
        grad[1:] += 0.002 * controls[1:]
        cost = 10.0 * (first_error @ first_error) + 0.001 * np.sum(controls[1:]**2) + penalty.sum()
        return float(cost), grad.ravel()

    def _arena_slack(self, flat, state):
        xy, _ = self._predict(flat, state)
        # A measured state can already be inside the buffer next to a wall.
        # Permit recovery from that state without increasing its penetration.
        upper = np.maximum(self.arena, state[:2])
        lower = np.minimum(-self.arena, state[:2])
        return np.concatenate((upper - xy, xy - lower)).ravel()

    def _arena_jacobian(self, flat, state):
        _, heading = self._predict(flat, state)
        orthogonal = np.column_stack((-heading[:, 1], heading[:, 0]))
        speed = flat.reshape(self.horizon, 2)[:, 0]
        turning = np.cumsum(speed[:, None] * orthogonal, axis=0)
        # A yaw-rate command only changes the heading at later prediction nodes.
        derivatives = np.zeros((self.horizon, 2, self.horizon, 2))
        derivatives[..., 0] = (self.dt * self.causal[..., None] * heading[None]).transpose(0, 2, 1)
        downstream = self.causal[..., None] * (turning[:, None] - turning[None, :])
        derivatives[..., 1] = (self.dt**2 * downstream).transpose(0, 2, 1)
        jacobian = derivatives.reshape(2 * self.horizon, 2 * self.horizon)
        return np.concatenate((-jacobian, jacobian))

    def solve(self, state, nominal, neighbors, nearest_obstacle):
        points = np.asarray(neighbors)
        if nearest_obstacle is not None:
            points = np.vstack((points, nearest_obstacle))
        initial = np.vstack((self.previous[1:], np.zeros((1, 2))))
        initial[0] = nominal
        constraints = () if self.arena is None else (
            {"type": "ineq", "fun": self._arena_slack, "jac": self._arena_jacobian, "args": (state,)},
        )
        result = minimize(self._objective, initial.ravel(), args=(state, nominal, points),
                          jac=True, bounds=self.bounds, constraints=constraints, method="SLSQP",
                          options={"maxiter": self.iterations, "ftol": 1e-5})
        feasible = (
            result.success and np.isfinite(result.x).all()
            and (self.arena is None or min(self._arena_slack(result.x, state)) >= -1e-5)
        )
        if not feasible:
            self.reset()
            return FilterResult(np.zeros(2), False)
        self.previous[:] = result.x.reshape(self.horizon, 2)
        return FilterResult(np.clip(self.previous[0], self.lower, self.upper), True)
