"""Standard Go2 actor, with forward speed selected from the last completed optical observation."""
import json
from pathlib import Path
import numpy as np
from motions_isaac import STAND, SURFACES, sha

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
                value[0] = float(vision.forward(max(0., relative_s), float(value[0])))
                value[2] = float(vision.selected_yaw)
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

    def issue(action):
        nonlocal pending_raw_action
        process_action(action)
        if vision is not None and tick >= warm:
            pending_raw_action = action[0].detach().cpu().numpy().copy()
        if tick >= warm - decimation:
            issued.append(tick)
            joint_cmds.append(action_term.processed_actions[0, joint_order].clone())

    def apply():
        apply_action()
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

    # Each native row is written once before its pose is forwarded to the camera.
    size = steps * decimation - warm + 1
    camera_rows = np.empty((size, 7), dtype=np.float32)
    truth_rows = np.empty((size, 10), dtype=np.float32)
    target_rows = np.empty((size, 12), dtype=np.float32)
    diagnostic_ticks = []
    diagnostic_stride = round(1 / (100 * physics_dt))

    def sample(dt):
        nonlocal tick
        update(dt)
        assert abs(dt - physics_dt) < 1e-9
        tick += 1
        if tick < warm:
            return
        i = tick - warm
        relative_s = i * physics_dt
        root_pose = robot.data.root_link_pose_w
        q = torch.nn.functional.normalize(root_pose[:, 3:], dim=-1)
        camera_rows[i, :3] = (root_pose[:, :3] + quat_apply(q, offset))[0].numpy()
        camera_rows[i, 3:] = q[0].numpy()
        truth_rows[i, :7] = root_pose[0].numpy()
        truth_rows[i, 7:] = robot.data.root_link_lin_vel_w[0].numpy()
        target_rows[i] = robot.data.joint_pos_target[0].numpy()
        if i % diagnostic_stride == diagnostic_stride - 1:
            # Use the actual preceding velocity for the finite difference in Isaac's IMU.
            _ = imu.data.ang_vel_b
        if i % diagnostic_stride == 0:
            pose = robot.data.body_link_pose_w
            basepose = pose[:, base]
            foot_rel = pose[:, body_feet, :3] - basepose[:, None, :3]
            local = quat_apply_inverse(q[:, None].expand(-1, 4, -1).contiguous(), foot_rel.contiguous())
            values = (imu.data.ang_vel_b, imu.data.lin_acc_b, robot.data.joint_pos, robot.data.joint_vel,
                      contacts.data.net_forces_w[:, feet_ids].norm(dim=-1), pose[:, body_feet, 2], local.reshape(1, -1))
            samples.append(torch.cat(values, dim=-1)[0])
            diagnostic_ticks.append(tick)
            if hasattr(vision, "telemetry"):
                vision.telemetry(relative_s, *(v[0].numpy().copy() for v in values[:5]))
            if hasattr(vision, "stance"):
                vision.stance(relative_s, local[0].numpy().copy(), values[4][0].numpy().copy())
        if vision is not None:
            vision.body.append((relative_s, truth_rows[i, :3], truth_rows[i, 3:7], truth_rows[i, 7:]))
            vision.sample(relative_s, camera_rows[i, :3], camera_rows[i, 3:], None)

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
    assert len(ticks) == len(camera_rows) and len(samples) == len(ticks[::diagnostic_stride])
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
        "diagnostic_time_s": timestamp(np.asarray(diagnostic_ticks)),
        "camera_position_m": camera_rows[None, :, :3],
        "camera_orientation_wxyz": camera_rows[None, :, 3:],
        "imu": mat[None, :, :6],
        "joints": mat[None, :, 6:30],
        "contacts_n": mat[None, :, 30:34],
        "foot_height_m": mat[None, :, 34:38],
        "joint_target_rad": target_rows[None],
        "foot_position_b_m": mat[None, :, 38:].reshape(1, -1, 4, 3),
        "command": np.stack([issued_schedule.get(int(t // decimation), schedule[int(t // decimation)]).numpy() for t in ticks])[None],
        "body_command_issued_s": timestamp(iss),
        "body_command_policy_use_s": timestamp(iss),
        "body_command_available_s": timestamp(iss) + delay,
        "body_command_m_s_rad_s": body,
        "joint_target_issued_s": timestamp(iss),
        "joint_target_applied_s": timestamp(app),
        "joint_target_available_s": timestamp(iss) + delay,
        "first_available_measurement_after_application_s": timestamp(app + diagnostic_stride),
        "joint_target_issued_rad": joint,
    }
    assert all(np.isfinite(x).all() for x in series.values())
    np.testing.assert_allclose(np.linalg.norm(camera_rows[:, 3:7], axis=-1), 1.0, atol=2e-6)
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
        "diagnostic_dt_s": diagnostic_stride * physics_dt,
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
            "subsequent_image_render": "native callback, 24 time-registered GS subposes per actually completed exposure",
        },
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"RECORDED {args.clip} {len(ticks)} physics samples and {len(app)} action events",
        flush=True,
    )
