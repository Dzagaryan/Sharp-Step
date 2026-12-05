"""Record one programmed Go2 gait with the released actor and native 200 Hz PhysX telemetry.

The validated recording hooks and observation/action order follow research-isaac5-cpu-v1/record.py.
New command schedules, starting positions and terrain seeds are specified in the delivery design.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

HERE = Path(__file__).resolve().parents[2] / "control_gs"
STAND = HERE.parent
SURFACES = {"flat": "flat mesh", "wave": "wave height field", "uneven": "random height field"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(args, vision=None):
    """Optional visual feedback hooks observe native samples and modify the subsequent yaw command."""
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
    spec = next(item for item in design["clips"] if item["clip_id"] == args.clip)
    cfg = UnitreeGo2RoughEnvCfg_PLAY()
    cfg.seed = spec["seed"]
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
        seed=spec["seed"],
    )
    cfg.scene.sharpstep_imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/base")
    cfg.events.reset_base.params["pose_range"] = {axis: (offset, offset) for axis, offset in spec["initial_pose"].items()}
    cfg.events.reset_base.params["velocity_range"] = {}
    physics_dt, decimation = cfg.sim.dt, cfg.decimation
    controller_dt = physics_dt * decimation
    assert np.isclose(1 / physics_dt, design["sample_hz"]) and np.isclose(
        1 / controller_dt, design["control_hz"]
    )
    warm = round(design["warmup_s"] / physics_dt)
    steps = round((design["duration_s"] + design["warmup_s"]) / controller_dt)
    schedule = torch.zeros((steps + 1, 3), dtype=torch.float32)
    native_clock = np.arange(steps + 1) * controller_dt - design["warmup_s"]
    waypoints = np.asarray(spec["command_waypoints"], dtype=float)
    for axis in range(3):
        schedule[:, axis] = torch.from_numpy(np.interp(native_clock, waypoints[:, 0], waypoints[:, axis + 1]))
    # The reference steering only issues body commands. The released policy still computes every joint target.
    # Heading feedback uses the actor's simulated body attitude explicitly for the prescribed 45° control.
    start_heading = [None]
    issued_schedule = {}

    def heading_command(raw_env, step):
        issued = schedule[step].clone()
        if spec.get("heading_target") is None:
            return issued
        wp = spec["heading_target"]
        w, x, y, z = raw_env.scene["robot"].data.root_quat_w[0].tolist()
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        relative_s = native_clock[step]
        if start_heading[0] is None or relative_s <= 0:
            start_heading[0] = yaw
        if wp["start_s"] <= relative_s < wp["end_s"]:
            target = start_heading[0] + np.deg2rad(wp["angle_deg"])
            error = np.arctan2(np.sin(target - yaw), np.cos(target - yaw))
            issued[2] = float(np.clip(wp["kp"] * error, -wp["rate_limit_rad_s"], wp["rate_limit_rad_s"]))
        return issued

    class ScheduledVelocity(UniformVelocityCommand):
        def _resample_command(self, indices):
            self.vel_command_b[indices] = schedule[0]

        def _update_command(self):
            step = min(steps, int(self._env.episode_length_buf[0]))
            value = heading_command(self._env, step)
            relative_s = float(native_clock[step])
            if vision is not None and relative_s >= -1e-10:
                value[2] = float(vision.steer(max(0., relative_s), float(value[2])))
            issued_schedule[step] = value.clone()
            self.vel_command_b.copy_(value)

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
    obs, _ = env.reset(seed=spec["seed"])
    assert tuple(obs["policy"].shape) == (1, 235)
    tick = 0
    samples, issued, applied, body_cmds, joint_cmds = [], [], [], [], []
    update, process_action, apply_action = (
        env.scene.update,
        env.action_manager.process_action,
        env.action_manager.apply_action,
    )

    pending_raw_action = None
    pending_history_target = None
    history_begin = warm - round(1.0 / physics_dt)

    def issue(action):
        nonlocal pending_raw_action, pending_history_target
        process_action(action)
        if history_begin <= tick < warm:
            pending_history_target = (tick, action_term.processed_actions[0,joint_order].clone())
        if vision is not None and tick >= warm:
            pending_raw_action = action[0].detach().cpu().numpy().copy()
        if tick >= warm - decimation:
            issued.append(tick)
            joint_cmds.append(action_term.processed_actions[0, joint_order].clone())

    def apply():
        nonlocal pending_history_target
        apply_action()
        if pending_history_target is not None and pending_history_target[0] == tick:
            target = pending_history_target[1]
            torch.testing.assert_close(target, robot.data.joint_pos_target[0])
            observed = env.command_manager.get_command("base_velocity")[0]
            vision.prehistory_issued((tick-warm)*physics_dt, observed.detach().cpu().numpy().copy(), target.detach().cpu().numpy().copy())
            pending_history_target = None
        if len(applied) < len(issued):
            torch.testing.assert_close(joint_cmds[-1], robot.data.joint_pos_target[0])
            applied.append(tick)
            if vision is not None and tick >= warm:
                assert pending_raw_action is not None
                relative_s = (tick - warm) * physics_dt
                observed = env.command_manager.get_command("base_velocity")[0]
                if hasattr(vision, "issued"):
                    vision.issued(relative_s, observed.detach().cpu().numpy().copy(),
                                  joint_cmds[-1].detach().cpu().numpy().copy())
                vision.applied(relative_s, float(observed[2]), pending_raw_action)

    def sample(dt):
        nonlocal tick
        update(dt)
        assert abs(dt - physics_dt) < 1e-9
        tick += 1
        if tick < history_begin:
            return
        pose = robot.data.body_link_pose_w
        basepose = pose[:, base]
        quat = torch.nn.functional.normalize(basepose[:, 3:], dim=-1)  # Isaac Sim 5.1 uses w,x,y,z.
        foot_rel = pose[:, body_feet, :3] - basepose[:, None, :3]
        local = quat_apply_inverse(quat[:, None].expand(-1, 4, -1).contiguous(), foot_rel.contiguous())
        if tick < warm:
            native = (imu.data.ang_vel_b, imu.data.lin_acc_b, robot.data.joint_pos, robot.data.joint_vel,
                      contacts.data.net_forces_w[:,feet_ids].norm(dim=-1), local)
            vision.prehistory_sample((tick-warm)*physics_dt, *(v[0].detach().cpu().numpy().copy() for v in native))
            return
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
        if vision is not None:
            relative_s = (tick - warm) * physics_dt
            if hasattr(vision, "telemetry"):
                vision.telemetry(relative_s, *(v[0].detach().cpu().numpy().copy() for v in values[2:7]))
            if hasattr(vision, "stance"):
                vision.stance(relative_s, local[0].detach().cpu().numpy().copy(),
                              values[6][0].detach().cpu().numpy().copy())
            camera, camera_quat, angular_velocity = (v[0].detach().cpu().numpy().copy() for v in values[:3])
            vision.sample(relative_s, camera, camera_quat, angular_velocity)

    env.scene.update = sample
    env.action_manager.process_action = issue
    env.action_manager.apply_action = apply
    with torch.inference_mode():
        for step in range(steps):
            observed = env.command_manager.get_command("base_velocity")[0]
            torch.testing.assert_close(observed, issued_schedule.get(step, schedule[step]))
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
        "command": np.stack([issued_schedule.get(int(t // decimation), schedule[int(t // decimation)]).numpy() for t in ticks])[None],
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
    meta = {
        "seed": spec["seed"],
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
        "scenario": spec["profile"],
        "clip_id": spec["clip_id"],
        "initial_pose": spec["initial_pose"],
        "command_waypoints": spec["command_waypoints"],
        "heading_target": spec.get("heading_target"),
        "terrain_id": spec["surface"],
        "surface_seed": spec["seed"],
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
        f"RECORDED {args.clip} {len(ticks)} physics samples and {len(app)} action events",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--clip", required=True)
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
