"""Reflect Go2 policy inputs and outputs across the robot's sagittal plane."""

import math

import torch


class BilateralPolicy:
    def __init__(self, env, policy):
        self.policy = policy
        robot = env.scene["robot"]
        device = env.device
        joint_names = list(robot.joint_names)
        action_names = list(env.action_manager.get_term("joint_pos")._joint_names)
        if joint_names != action_names:
            raise ValueError("This reflection requires shared joint and action ordering")
        other_side = str.maketrans({"L": "R", "R": "L"})
        self.joints = torch.tensor([
            joint_names.index(name[0] + name[1].translate(other_side) + name[2:])
            for name in joint_names
        ], device=device)
        self.joint_signs = torch.tensor([
            -1.0 if name.endswith("_hip_joint") else 1.0 for name in joint_names
        ], device=device)
        pattern = env.scene.sensors["height_scanner"].cfg.pattern_cfg
        rays, _ = pattern.func(pattern, device)
        reflected = rays.clone()
        reflected[:, 1].neg_()
        distance, ray_indices = torch.cdist(reflected, rays, compute_mode="donot_use_mm_for_euclid_dist").min(dim=1)
        torch.testing.assert_close(distance, torch.zeros_like(distance), atol=1e-5, rtol=0)

        identity = torch.arange(3, device=device)
        def axes(signs):
            return identity, torch.tensor(signs, dtype=torch.float32, device=device)

        maps = {
            "base_lin_vel": axes((1, -1, 1)),
            "base_ang_vel": axes((-1, 1, -1)),
            "projected_gravity": axes((1, -1, 1)),
            "velocity_commands": axes((1, -1, -1)),
            "joint_pos": (self.joints, self.joint_signs),
            "joint_vel": (self.joints, self.joint_signs),
            "actions": (self.joints, self.joint_signs),
            "height_scan": (ray_indices, torch.ones_like(distance)),
        }
        observation_manager = env.observation_manager
        terms = observation_manager.active_terms["policy"]
        if set(terms) != set(maps):
            raise ValueError(f"Unhandled policy observation terms {terms}")
        perm, signs = [], []
        offset = 0
        for term, dims in zip(terms, observation_manager.group_obs_term_dim["policy"], strict=True):
            term_permutation, term_signs = maps[term]
            if math.prod(dims) != term_permutation.numel():
                raise ValueError(f"Unexpected observation shape for {term}: {dims}")
            perm.append(offset + term_permutation)
            signs.append(term_signs)
            offset += term_permutation.numel()
        self.observations = torch.cat(perm)
        self.observation_signs = torch.cat(signs)
        for indices, sign in [(self.joints, self.joint_signs), (self.observations, self.observation_signs)]:
            torch.testing.assert_close(indices[indices], torch.arange(len(indices), device=device))
            torch.testing.assert_close(sign * sign[indices], torch.ones_like(sign))

    def __call__(self, observations, blend):
        mirrored = observations.clone()
        mirrored["policy"] = observations["policy"][:, self.observations] * self.observation_signs
        direct = self.policy(observations)
        reflected = self.policy(mirrored)[:, self.joints] * self.joint_signs
        return direct + blend * (reflected - direct)
