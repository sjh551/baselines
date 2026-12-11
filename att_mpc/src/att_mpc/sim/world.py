"""Ranger adapter for the paper's forward-speed and yaw-rate commands."""

from robot_rl.sim.world import BulletWorld


class UnicycleWorld(BulletWorld):
    def command_twists(self, commands):
        for robot, (forward_speed, yaw_rate) in zip(self.robots, commands, strict=True):
            # The existing Ranger.command tracks a heading. Use its wheel actuator
            # directly to execute the rate that the policy and MPC both predict.
            robot._drive(float(forward_speed), 0.0, float(yaw_rate))
