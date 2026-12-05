"""Bounded line tracking for the flat-ground Go2 simulator trials."""

import torch

from isaaclab.envs.mdp import UniformVelocityCommand
from isaaclab.utils.math import wrap_to_pi


class LineControl(UniformVelocityCommand):
    mode = "baseline"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.cross_track_integral = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.cross_track_integral[env_ids] = 0

    def _update_command(self):
        super()._update_command()
        base = self.robot.data
        y = base.root_pos_w.torch[:, 1] - self._env.scene.env_origins[:, 1]
        yaw = base.heading_w.torch
        speed = self.cfg.ranges.lin_vel_x[0]

        if self.mode == "baseline":
            target = torch.atan(-y / speed).clamp(-0.44, 0.44)
            self.vel_command_b[:, 2] = (1.5 * wrap_to_pi(target - yaw)).clamp(-0.5, 0.5)
            return

        self.cross_track_integral.add_(y * self._env.step_dt).clamp_(-0.12, 0.12)
        if self.mode in ("yaw_trim", "yaw_pi"):
            correction = 1.8 * y
            if self.mode == "yaw_pi":
                correction = correction + 1.3 * self.cross_track_integral
            target = (-0.055 + torch.atan(-correction / speed)).clamp(-0.44, 0.44)
            self.vel_command_b[:, 2] = (3.0 * wrap_to_pi(target - yaw)).clamp(-0.5, 0.5)
        elif self.mode == "lateral_pi":
            lateral = (-0.05 - 2.0 * y - 1.4 * self.cross_track_integral).clamp(-0.20, 0.20)
            cosine, sine = torch.cos(yaw), torch.sin(yaw)
            self.vel_command_b[:, 0] = cosine * speed + sine * lateral
            self.vel_command_b[:, 1] = (-sine * speed + cosine * lateral).clamp(-0.25, 0.25)
            self.vel_command_b[:, 2] = (2.5 * wrap_to_pi(-yaw)).clamp(-0.5, 0.5)
        else:
            raise ValueError(f"Unknown line controller {self.mode}")
