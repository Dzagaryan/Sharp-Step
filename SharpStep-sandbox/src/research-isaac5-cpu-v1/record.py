"""Record one member of a predeclared paired Go2 CPU trial in its own fresh Kit process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
STAND = HERE.parents[1]
SURFACES = {"flat": "flat mesh", "wave": "wave height field", "uneven": "random height field"}
CHANNEL = {"turn": 2, "braking": 0, "lateral": 1}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(args):
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
    from isaaclab.sensors import ImuCfg
    from isaaclab.terrains import (
        HfRandomUniformTerrainCfg,
        HfWaveTerrainCfg,
        MeshPlaneTerrainCfg,
        TerrainGeneratorCfg,
    )
    from isaaclab.utils.math import quat_apply, quat_apply_inverse
    from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import (
        UnitreeGo2RoughEnvCfg_PLAY,
    )

    design = json.loads(args.design.read_text())
    spec = next(item for item in design["pairs"] if item["seed"] == args.seed)
    cfg = UnitreeGo2RoughEnvCfg_PLAY()
    cfg.seed = args.seed
    cfg.sim.device = "cpu"
    cfg.scene.num_envs = 1
    cfg.episode_length_s = design["duration_s"] + design["warmup_s"] + 3
    cfg.curriculum = None
    cfg.scene.robot.spawn.usd_path = str(args.assets / "go2.usd")
    cfg.scene.sky_light = None
    cfg.scene.terrain.visual_material = None
    cfg.scene.terrain.terrain_type = "generator"
    terrains = {
        "flat": MeshPlaneTerrainCfg(proportion=1.0),
        "wave": HfWaveTerrainCfg(proportion=1.0, amplitude_range=(0.045, 0.045), num_waves=15),
        "uneven": HfRandomUniformTerrainCfg(
            proportion=1.0, noise_range=(-0.025, 0.025), noise_step=0.005, downsampled_scale=0.25
        ),
    }
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(30.0, 30.0),
        num_rows=1,
        num_cols=1,
        sub_terrains={spec["surface"]: terrains[spec["surface"]]},
        seed=args.seed,
    )
    cfg.scene.sharpstep_imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/base")
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    physics_dt, decimation = cfg.sim.dt, cfg.decimation
    controller_dt = physics_dt * decimation
    assert np.isclose(1 / physics_dt, design["sample_hz"]) and np.isclose(
        1 / controller_dt, design["control_hz"]
    )
    warm = round(design["warmup_s"] / physics_dt)
    steps = round((design["duration_s"] + design["warmup_s"]) / controller_dt)
    schedule = torch.zeros((steps + 1, 3), dtype=torch.float32)
    schedule[:, 0] = spec["initial_vx"]
    onset = round((spec["onset_s"] + design["warmup_s"]) / controller_dt)
    if args.branch == "change":
        channel = CHANNEL[spec["maneuver"]]
        initial = float(schedule[0, channel])
        ramp = torch.arange(1, steps + 2 - onset, dtype=torch.float32)
        mix = (ramp * controller_dt / design["command_ramp_s"]).clamp_max(1.0)
        schedule[onset:, channel] = initial + (spec["amplitude"] - initial) * mix

    class ScheduledVelocity(UniformVelocityCommand):
        def _resample_command(self, indices):
            self.vel_command_b[indices] = schedule[0]

        def _update_command(self):
            self.vel_command_b.copy_(schedule[self._env.episode_length_buf.clamp(max=steps)])

    cmd_cfg = cfg.commands.base_velocity
    cmd_cfg.class_type = ScheduledVelocity
    cmd_cfg.heading_command = cmd_cfg.debug_vis = False
    cmd_cfg.ranges.heading = None
    cmd_cfg.resampling_time_range = (cfg.episode_length_s, cfg.episode_length_s)
    env = ManagerBasedRLEnv(cfg=cfg)
    # Rough Go2's released actor has three ELU layers and 235 ordered observations.
    actor = torch.nn.Sequential(
        torch.nn.Linear(235, 512),
        torch.nn.ELU(),
        torch.nn.Linear(512, 256),
        torch.nn.ELU(),
        torch.nn.Linear(256, 128),
        torch.nn.ELU(),
        torch.nn.Linear(128, 12),
    )
    weights = torch.load(args.assets / "policy.pt", map_location="cpu", weights_only=True)["actor_state_dict"]
    actor.load_state_dict({k.removeprefix("mlp."): v for k, v in weights.items() if k.startswith("mlp.")})
    actor.eval()
    robot, imu, contacts = env.scene["robot"], env.scene["sharpstep_imu"], env.scene["contact_forces"]
    base = robot.body_names.index("base")
    feet_ids, feet_names = contacts.find_bodies(".*_foot")
    assert len(feet_ids) == 4
    body_feet = [robot.body_names.index(name) for name in feet_names]
    offset = torch.tensor(design["camera_offset_m"], dtype=torch.float32).reshape(1, 3)
    action_names = env.action_manager.active_terms
    assert len(action_names) == 1
    action_term = env.action_manager.get_term(action_names[0])
    joint_order = [action_term.IO_descriptor.joint_names.index(name) for name in robot.joint_names]
    obs, _ = env.reset(seed=args.seed)
    assert tuple(obs["policy"].shape) == (1, 235)
    tick = 0
    samples, issued, applied, body_cmds, joint_cmds = [], [], [], [], []
    update, process_action, apply_action = (
        env.scene.update,
        env.action_manager.process_action,
        env.action_manager.apply_action,
    )

    def issue(action):
        process_action(action)
        if tick >= warm - decimation:
            issued.append(tick)
            joint_cmds.append(action_term.processed_actions[0, joint_order].clone())

    def apply():
        apply_action()
        if len(applied) < len(issued):
            torch.testing.assert_close(joint_cmds[-1], robot.data.joint_pos_target[0])
            applied.append(tick)

    def sample(dt):
        nonlocal tick
        update(dt)
        assert abs(dt - physics_dt) < 1e-9
        tick += 1
        if tick < warm:
            return
        pose = robot.data.body_link_pose_w
        basepose = pose[:, base]
        quat = torch.nn.functional.normalize(basepose[:, 3:], dim=-1)  # Isaac Sim 5.1 uses w,x,y,z.
        foot_rel = pose[:, body_feet, :3] - basepose[:, None, :3]
        local = quat_apply_inverse(quat[:, None].expand(-1, 4, -1).contiguous(), foot_rel.contiguous())
        values = (
            basepose[:, :3] + quat_apply(quat, offset),
            quat,
            imu.data.ang_vel_b,
            imu.data.lin_acc_b,
            robot.data.joint_pos,
            robot.data.joint_vel,
            contacts.data.net_forces_w[:, feet_ids].norm(dim=-1),
            pose[:, body_feet, 2],
            robot.data.joint_pos_target,
            local.reshape(1, -1),
        )
        samples.append(torch.cat(values, dim=-1)[0])

    env.scene.update = sample
    env.action_manager.process_action = issue
    env.action_manager.apply_action = apply
    with torch.inference_mode():
        for step in range(steps):
            observed = env.command_manager.get_command("base_velocity")[0]
            torch.testing.assert_close(observed, schedule[step])
            if tick >= warm - decimation:
                body_cmds.append(observed.clone())
            obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
            if term.any() or trunc.any():
                raise RuntimeError(f"Unexpected reset at simulator step {step}")
    ticks = np.arange(warm, steps * decimation + 1)
    assert len(ticks) == len(samples)
    mat = torch.stack(samples).numpy()
    body = torch.stack(body_cmds).numpy()[None]
    joint = torch.stack(joint_cmds).numpy()[None]
    iss = np.array(issued)
    app = np.array(applied)
    assert (
        len(iss) == len(app) == body.shape[1]
        and np.all(np.diff(iss) == decimation)
        and np.array_equal(iss, app)
    )

    def timestamp(seq):
        return (seq - warm) * physics_dt

    delay = design["observer_transport_ms"] * 0.001
    series = {
        "time_s": timestamp(ticks),
        "camera_position_m": mat[None, :, :3],
        "camera_orientation_wxyz": mat[None, :, 3:7],
        "imu": mat[None, :, 7:13],
        "joints": mat[None, :, 13:37],
        "contacts_n": mat[None, :, 37:41],
        "foot_height_m": mat[None, :, 41:45],
        "joint_target_rad": mat[None, :, 45:57],
        "foot_position_b_m": mat[None, :, 57:69].reshape(1, -1, 4, 3),
        "command": schedule[ticks // decimation].numpy()[None],
        "body_command_issued_s": timestamp(iss),
        "body_command_policy_use_s": timestamp(iss),
        "body_command_available_s": timestamp(iss) + delay,
        "body_command_m_s_rad_s": body,
        "joint_target_issued_s": timestamp(iss),
        "joint_target_applied_s": timestamp(app),
        "joint_target_available_s": timestamp(iss) + delay,
        "first_imu_sample_after_application_s": timestamp(app + 1),
        "joint_target_issued_rad": joint,
    }
    assert all(np.isfinite(x).all() for x in series.values())
    np.testing.assert_allclose(np.linalg.norm(mat[:, 3:7], axis=-1), 1.0, atol=2e-6)
    stored = np.searchsorted(app, ticks - 1e-8, side="right") - 1
    np.testing.assert_array_equal(series["joint_target_rad"], joint[:, stored])
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(out / "trajectory.npz", **series)
    profile = (
        {"turn": "turn", "braking": "speed_change", "lateral": "combined"}[spec["maneuver"]]
        if args.branch == "change"
        else "steady"
    )
    meta = {
        "seed": args.seed,
        "surface": SURFACES[spec["surface"]],
        "robot": "Unitree Go2",
        "task": "Go2 rough policy, Isaac Sim 5.1.0 CPU",
        "sample_dt_s": physics_dt,
        "controller_dt_s": controller_dt,
        "warmup_s": design["warmup_s"],
        "camera_offset_m": design["camera_offset_m"],
        "camera_axes": "x forward, y left, z up",
        "imu": "body gyro rad/s, body proper acceleration m/s²",
        "joint_names": robot.joint_names,
        "foot_names": feet_names,
        "reset_environments": [],
        "command_clock": {
            "observer_transport_delay_ms": design["observer_transport_ms"],
            "body_command_clock": "issued and consumed on same simulated control tick",
            "joint_target_clock": "callback after calculating action and at first application",
            "observer_availability": "modeled transport; not a physical receipt time",
        },
        "policy_inputs": env.observation_manager.active_terms["policy"],
        "runs": [
            {
                "profile": profile,
                "environment_index": int(args.branch == "change"),
                "branch": args.branch,
                "maneuver_issued_s": {spec["maneuver"]: spec["onset_s"]} if args.branch == "change" else {},
                "fork_s": spec["onset_s"],
            }
        ],
        "terrain_id": spec["surface"],
        "surface_seed": args.seed,
        "provenance": {
            "isaac_sim": "5.1.0.0",
            "isaaclab_package": "0.54.3",
            "torch": str(torch.__version__),
            "recorder_sha256": sha(Path(__file__)),
            "design_sha256": sha(args.design),
            "robot_manifest_sha256": sha(args.assets / "SHA256SUMS"),
            "policy_sha256": sha(args.assets / "policy.pt"),
            "physics": "PhysX CPU",
            "subsequent_image_render": "separate",
        },
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"RECORDED {args.seed} {args.branch} {len(ticks)} physics samples and {len(app)} action events",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--design", type=Path, default=HERE / "design.json")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--branch", choices=["steady", "change"], required=True)
    p.add_argument("--assets", type=Path, default=STAND / "assets/go2-rough")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    from isaaclab.app import AppLauncher

    try:
        launcher = AppLauncher(headless=True, device="cpu")
        collect(args)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
