"""Record independent Go2 trajectories at every PhysX step for camera experiments."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from isaaclab.app import AppLauncher


PROFILES = ("steady", "speed_change", "turn", "combined")
SURFACES = {"flat": "flat mesh", "wave": "wave height field", "uneven": "random height field"}
WARMUP_S = 2.0
DURATION_S = 12.0
CAMERA_OFFSET = (0.15, 0.0, 0.15)
TASKS = {terrain: f"Isaac-Velocity-{terrain.title()}-UnitreeGo2" for terrain in ("flat", "rough")}


def command_schedules(times: np.ndarray, repeats: int, seed: int, timed_maneuvers=False) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    times = times - WARMUP_S
    schedules, runs = [], []
    for profile in PROFILES:
        for _ in range(repeats):
            speed = rng.uniform(0.32, 0.69)
            low = rng.uniform(0.04, 0.16)
            turn = rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55)
            offset = rng.uniform(-0.35, 0.35)
            vx = np.full_like(times, speed)
            yaw = np.zeros_like(times)
            events = {}
            if profile in ("speed_change", "combined"):
                accel = rng.uniform(1.0, 1.7) if timed_maneuvers else 1.2 + offset
                brake = rng.uniform(4.65, 5.65) if timed_maneuvers else 5.0 + offset
                vx = np.interp(times, [-2, accel, accel + .8, brake, brake + .8, 7, 8, 12],
                               [low, low, speed, speed, 0, 0, 0.8 * speed, 0.8 * speed])
                events.update(acceleration=accel, braking=brake)
            if profile in ("turn", "combined"):
                onset = rng.uniform(2.20, 3.25) if timed_maneuvers else 2.5 + offset
                yaw = np.interp(times, [-2, onset, onset + .6, 5.1 + offset, 5.8 + offset, 8, 8.6, 10, 10.6, 12],
                                [0, 0, turn, turn, 0, 0, -turn, -turn, 0, 0])
                events["turn"] = onset
            run = {"profile": profile, "environment_index": len(runs)}
            if timed_maneuvers:
                run["maneuver_issued_s"] = {
                    name: float(times[np.searchsorted(times, onset, side="right")]) for name, onset in events.items()
                }
            runs.append(run)
            schedules.append(np.column_stack((vx, np.zeros_like(times), yaw)))
    return np.stack(schedules, axis=1).astype(np.float32), runs


def record(args: argparse.Namespace, device: str) -> None:
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
    from isaaclab.sensors import ImuCfg
    from isaaclab.terrains import HfRandomUniformTerrainCfg, HfWaveTerrainCfg, MeshPlaneTerrainCfg, TerrainGeneratorCfg
    from isaaclab.utils.math import quat_apply, quat_apply_inverse
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config

    task = TASKS[args.policy]
    cfg, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=("physics=isaacsim_physx",))
    physics_dt = cfg.sim.dt
    controller_dt = physics_dt * cfg.decimation
    policy_steps = round((WARMUP_S + DURATION_S) / controller_dt)
    warmup_ticks = round(WARMUP_S / physics_dt)
    schedule_array, runs = command_schedules(np.arange(policy_steps + 1) * controller_dt, args.repeats,
                                            args.seed, args.timed_maneuvers)
    schedule = torch.as_tensor(schedule_array, device=device)
    env_ids = torch.arange(len(runs), device=device)

    class ScheduledVelocity(UniformVelocityCommand):
        def _resample_command(self, indices):
            self.vel_command_b[indices] = schedule[0, indices]

        def _update_command(self):
            steps = self._env.episode_length_buf.clamp(max=policy_steps)
            self.vel_command_b.copy_(schedule[steps, env_ids])

    cfg.seed = args.seed
    cfg.sim.device = device
    cfg.scene.num_envs = len(runs)
    cfg.episode_length_s = WARMUP_S + DURATION_S + 3.0
    cfg.curriculum = None
    cfg.scene.robot.spawn.usd_path = str(args.assets / "go2.usd")
    cfg.scene.sky_light = None
    cfg.scene.terrain.visual_material = None
    cfg.scene.terrain.terrain_type = "generator"
    surfaces = {
        "flat": MeshPlaneTerrainCfg(proportion=1.0),
        "wave": HfWaveTerrainCfg(proportion=1.0, amplitude_range=(0.045, 0.045), num_waves=15),
        "uneven": HfRandomUniformTerrainCfg(
            proportion=1.0, noise_range=(-0.025, 0.025), noise_step=0.005, downsampled_scale=0.25,
        ),
    }
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(30.0, 30.0), num_rows=1, num_cols=1,
        sub_terrains={args.surface: surfaces[args.surface]},
        seed=args.seed,
    )
    cfg.scene.sharpstep_imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/base")
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    command = cfg.commands.base_velocity
    command.class_type = ScheduledVelocity
    command.heading_command = command.debug_vis = False
    command.ranges.heading = None
    command.resampling_time_range = (cfg.episode_length_s, cfg.episode_length_s)

    agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
    env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=cfg), clip_actions=agent.clip_actions)
    try:
        raw = env.unwrapped
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=device)
        runner.load(str(args.assets / "policy.pt"), map_location=device)
        policy = runner.get_inference_policy(device=device)
        robot = raw.scene["robot"]
        imu = raw.scene["sharpstep_imu"]
        contact = raw.scene["contact_forces"]
        base = robot.body_names.index("base")
        contact_ids, feet = contact.find_sensors(".*_foot")
        if len(feet) != 4:
            raise RuntimeError(f"Expected four foot sensors, found {feet}")
        foot_ids = [robot.body_names.index(name) for name in feet]
        offset = torch.tensor(CAMERA_OFFSET, device=device).expand(len(runs), 3)
        frames = []
        control_frames = []
        errors = torch.zeros(len(runs), dtype=torch.bool, device=device)
        tick = 0
        original_update = raw.scene.update
        original_process_action = raw.action_manager.process_action
        original_apply_action = raw.action_manager.apply_action
        body_events, joint_events, joint_applications = [], [], []
        if args.timed_maneuvers:
            terms = raw.action_manager.active_terms
            if len(terms) != 1:
                raise ValueError("Timestamp audit requires one joint-position action term")
            term = raw.action_manager.get_term(terms[0])
            names = term.IO_descriptor.joint_names
            joint_order = [names.index(name) for name in robot.joint_names]

        def process_action_and_record(action):
            original_process_action(action)
            if tick >= warmup_ticks - cfg.decimation:
                joint_events.append((tick, term.processed_actions[:, joint_order].clone()))

        def apply_action_and_record():
            original_apply_action()
            if len(joint_applications) < len(joint_events):
                issued, values = joint_events[-1]
                torch.testing.assert_close(values, robot.data.joint_pos_target.torch)
                joint_applications.append((issued, tick))

        def update_and_record(dt):
            nonlocal tick
            original_update(dt)
            if abs(dt - physics_dt) > 1e-9:
                raise RuntimeError(f"Expected scene updates every {physics_dt:g} s, got {dt:g} s")
            tick += 1
            if tick < warmup_ticks:
                return
            bodies = robot.data.body_link_pose_w.torch
            pose = bodies[:, base]
            quat = torch.nn.functional.normalize(pose[:, 3:], dim=-1)
            imu_data = imu.data
            frames.append(torch.cat((
                pose[:, :3] + quat_apply(quat, offset), quat[:, [3, 0, 1, 2]],
                imu_data.ang_vel_b.torch, imu_data.lin_acc_b.torch,
                robot.data.joint_pos.torch, robot.data.joint_vel.torch,
                contact.data.net_normal_forces_w.torch[:, contact_ids].norm(dim=-1),
                bodies[:, foot_ids, 2],
            ), dim=-1))
            if args.include_control_state:
                foot_offset_w = bodies[:, foot_ids, :3] - pose[:, None, :3]
                attitude = quat[:, None].expand(-1, len(foot_ids), -1)
                foot_position_b = quat_apply_inverse(attitude.contiguous(), foot_offset_w.contiguous())
                control_frames.append(torch.cat((robot.data.joint_pos_target.torch,
                                                 foot_position_b.flatten(1)), dim=-1))

        raw.scene.update = update_and_record
        if args.timed_maneuvers:
            raw.action_manager.process_action = process_action_and_record
            raw.action_manager.apply_action = apply_action_and_record
        try:
            with torch.inference_mode():
                observations = env.get_observations()
                for index in range(1, policy_steps + 1):
                    if args.timed_maneuvers and tick >= warmup_ticks - cfg.decimation:
                        # Command manager issues the command at the preceding step boundary;
                        # these are the exact values the policy consumes at that boundary.
                        consumed = raw.command_manager.get_command("base_velocity").clone()
                        torch.testing.assert_close(consumed[~errors], schedule[index - 1, ~errors])
                        body_events.append((tick, consumed))
                    observations, _, done, _ = env.step(policy(observations))
                    errors |= done.bool()
                    if index % 100 == 0:
                        print(f"Recorded through simulation t={index * controller_dt:.1f} s", flush=True)
                    torch.testing.assert_close(raw.command_manager.get_command("base_velocity")[~errors], schedule[index, ~errors])
        finally:
            raw.scene.update = original_update
            raw.action_manager.process_action = original_process_action
            raw.action_manager.apply_action = original_apply_action

        ticks = np.arange(warmup_ticks, policy_steps * cfg.decimation + 1)
        if tick != policy_steps * cfg.decimation or len(frames) != len(ticks):
            raise RuntimeError("Recorded timestamps do not match the number of physics steps")
        keep = ~errors.cpu().numpy()
        if not keep.any():
            raise RuntimeError("All environments reset during recording")
        data = torch.stack(frames).cpu().numpy().transpose(1, 0, 2)[keep]
        if not np.isfinite(data).all():
            raise RuntimeError("Trajectory contains nonfinite sensor data")
        commands = schedule_array[ticks // cfg.decimation].transpose(1, 0, 2)[keep]
        joint_end = 13 + 2 * len(robot.joint_names)
        extra = {}
        if args.include_control_state:
            if len(control_frames) != len(ticks):
                raise RuntimeError("Control timestamps differ from the main recording")
            state = torch.stack(control_frames).cpu().numpy().transpose(1, 0, 2)[keep]
            if not np.isfinite(state).all():
                raise RuntimeError("Control telemetry contains nonfinite values")
            extra = {"joint_target_rad": state[..., :len(robot.joint_names)],
                     "foot_position_b_m": state[..., len(robot.joint_names):].reshape(*state.shape[:2], len(feet), 3)}
        if args.timed_maneuvers:
            body_ticks = np.asarray([t for t, _ in body_events])
            issued_ticks, applied_ticks = np.asarray(joint_applications).T
            np.testing.assert_array_equal(body_ticks, issued_ticks)
            np.testing.assert_array_equal(issued_ticks, [t for t, _ in joint_events])
            np.testing.assert_array_equal(np.diff(issued_ticks), cfg.decimation)
            if np.any(applied_ticks < issued_ticks) or np.any(applied_ticks - issued_ticks >= cfg.decimation):
                raise RuntimeError("Joint actions applied outside their control interval")
            body_values = torch.stack([cmd for _, cmd in body_events]).cpu().numpy().transpose(1, 0, 2)[keep]
            joint_values = torch.stack([cmd for _, cmd in joint_events]).cpu().numpy().transpose(1, 0, 2)[keep]
            first_imu_ticks = applied_ticks + 1
            valid = first_imu_ticks >= warmup_ticks
            np.testing.assert_allclose(joint_values[:, valid], extra["joint_target_rad"][:, first_imu_ticks[valid] - warmup_ticks])
            relative = lambda event_ticks: (event_ticks - warmup_ticks) * physics_dt
            transport = args.command_delivery_ms / 1000
            extra.update(
                body_command_issued_s=relative(body_ticks),
                body_command_policy_use_s=relative(body_ticks),
                body_command_available_s=relative(body_ticks) + transport,
                body_command_m_s_rad_s=body_values,
                joint_target_issued_s=relative(issued_ticks),
                joint_target_applied_s=relative(applied_ticks),
                joint_target_available_s=relative(issued_ticks) + transport,
                first_imu_sample_after_application_s=relative(first_imu_ticks),
                joint_target_issued_rad=joint_values,
            )
        args.output.mkdir()
        np.savez_compressed(
            args.output / "trajectories.npz", time_s=(ticks - warmup_ticks) * physics_dt,
            camera_position_m=data[..., :3], camera_orientation_wxyz=data[..., 3:7], imu=data[..., 7:13],
            joints=data[..., 13:joint_end], contacts_n=data[..., joint_end:joint_end + 4],
            foot_height_m=data[..., joint_end + 4:], command=commands, **extra,
        )
        meta = {
            "seed": args.seed, "robot": "Unitree Go2", "task": task, "surface": SURFACES[args.surface],
            "sample_dt_s": physics_dt, "controller_dt_s": controller_dt, "warmup_s": WARMUP_S,
            "camera_offset_m": CAMERA_OFFSET, "camera_axes": "x forward, y left, z up",
            "imu": "body gyro rad/s, body proper acceleration m/s²",
            "joint_names": robot.joint_names, "foot_names": feet,
            "runs": [run for run, valid in zip(runs, keep, strict=True) if valid],
            "reset_environments": np.flatnonzero(~keep).tolist(),
        }
        if args.include_control_state:
            meta["control_state"] = {
                "joint_target_rad": "Latest applied joint target, observed at the corresponding physics timestamp",
                "foot_position_b_m": "Simulation leg kinematics in base coordinates, in foot_names order",
            }
        if args.timed_maneuvers:
            meta["command_clock"] = {
                "domain": "Simulation seconds from the end of warmup",
                "observer_transport_delay_ms": args.command_delivery_ms,
                "body_command_clock": "Command-manager update and next policy consumption share a simulation boundary",
                "joint_target_clock": "Processed action issuance and first application are separately observed before physics",
                "observer_availability": "Simulated delivery from issuance. The observer link is not measured hardware.",
                "first_imu_sample_after_application_s": "First completed physics step after the action is applied",
            }
        (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"Saved {len(data)} uninterrupted trajectories, {len(ticks)} samples at {1 / physics_dt:g} Hz", flush=True)
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--policy", choices=TASKS, default="flat")
    parser.add_argument("--surface", choices=SURFACES, default="flat")
    parser.add_argument("--include-control-state", action="store_true")
    parser.add_argument("--timed-maneuvers", action="store_true")
    parser.add_argument("--command-delivery-ms", type=float, default=0)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(visualizer=["none"])
    args = parser.parse_args()
    if not 1 <= args.repeats <= 8:
        parser.error("repeats must be between 1 and 8")
    if not np.isfinite(args.command_delivery_ms) or args.command_delivery_ms < 0:
        parser.error("command delivery delay must be finite and nonnegative")
    if args.command_delivery_ms and not args.timed_maneuvers:
        parser.error("command delivery delay requires timed maneuvers")
    args.include_control_state |= args.timed_maneuvers
    launcher = AppLauncher(args)
    try:
        record(args, launcher.device)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
