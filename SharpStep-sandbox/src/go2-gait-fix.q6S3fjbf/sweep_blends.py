"""Record independent Go2 trajectories at every PhysX step for camera experiments."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from isaaclab.app import AppLauncher
from bilateral_policy import BilateralPolicy


PROFILES = ("steady", "speed_change", "turn", "combined")
SURFACES = {"flat": "flat mesh", "wave": "wave height field", "uneven": "random height field"}
WARMUP_S = 2.0
DURATION_S = 12.0
CAMERA_OFFSET = (0.15, 0.0, 0.15)
TASKS = {terrain: f"Isaac-Velocity-{terrain.title()}-UnitreeGo2" for terrain in ("flat", "rough")}


def command_schedules(times: np.ndarray, repeats: int, seed: int) -> tuple[np.ndarray, list[dict]]:
    conditions = [(speed, blend) for speed in (0.40, 0.60, 0.70) for blend in (0.0, 0.15, 0.3, 0.5)]
    choices = np.random.default_rng(seed).permutation(np.tile(np.arange(len(conditions)), repeats))
    schedule = np.zeros((len(times), len(choices), 3), dtype=np.float32)
    schedule[:, :, 0] = [conditions[index][0] for index in choices]
    return schedule, [
        {"profile": "steady", "environment_index": env, "target_m_s": conditions[choice][0],
         "mirror_blend": conditions[choice][1]}
        for env, choice in enumerate(choices)
    ]


def record(args: argparse.Namespace, device: str) -> None:
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
    from isaaclab.sensors import ImuCfg
    from isaaclab.terrains import HfRandomUniformTerrainCfg, HfWaveTerrainCfg, MeshPlaneTerrainCfg, TerrainGeneratorCfg
    from isaaclab.utils.math import quat_apply
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config

    task = TASKS[args.policy]
    cfg, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=("physics=isaacsim_physx",))
    physics_dt = cfg.sim.dt
    controller_dt = physics_dt * cfg.decimation
    policy_steps = round((WARMUP_S + DURATION_S) / controller_dt)
    warmup_ticks = round(WARMUP_S / physics_dt)
    schedule_array, runs = command_schedules(np.arange(policy_steps + 1) * controller_dt, args.repeats, args.seed)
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
        policy = BilateralPolicy(raw, runner.get_inference_policy(device=device))
        blend = torch.tensor([entry["mirror_blend"] for entry in runs], device=device).unsqueeze(-1)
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
        errors = torch.zeros(len(runs), dtype=torch.bool, device=device)
        tick = 0
        original_update = raw.scene.update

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

        raw.scene.update = update_and_record
        try:
            with torch.inference_mode():
                observations = env.get_observations()
                for index in range(1, policy_steps + 1):
                    observations, _, done, _ = env.step(policy(observations, blend))
                    errors |= done.bool()
                    if index % 100 == 0:
                        print(f"Recorded through simulation t={index * controller_dt:.1f} s", flush=True)
                    torch.testing.assert_close(raw.command_manager.get_command("base_velocity")[~errors], schedule[index, ~errors])
        finally:
            raw.scene.update = original_update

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
        args.output.mkdir()
        np.savez_compressed(
            args.output / "trajectories.npz", time_s=(ticks - warmup_ticks) * physics_dt,
            camera_position_m=data[..., :3], camera_orientation_wxyz=data[..., 3:7], imu=data[..., 7:13],
            joints=data[..., 13:joint_end], contacts_n=data[..., joint_end:joint_end + 4],
            foot_height_m=data[..., joint_end + 4:], command=commands,
        )
        meta = {
            "seed": args.seed, "robot": "Unitree Go2", "task": task, "surface": SURFACES[args.surface],
            "sample_dt_s": physics_dt, "controller_dt_s": controller_dt, "warmup_s": WARMUP_S,
            "camera_offset_m": CAMERA_OFFSET, "camera_axes": "x forward, y left, z up",
            "imu": "body gyro rad/s, body proper acceleration m/s²",
            "joint_names": robot.joint_names, "foot_names": feet,
            "runs": [run for run, valid in zip(runs, keep, strict=True) if valid],
            "reset_environments": np.flatnonzero(~keep).tolist(),
            "all_attempts": runs,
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
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(visualizer=["none"])
    args = parser.parse_args()
    if not 1 <= args.repeats <= 8:
        parser.error("repeats must be between 1 and 8")
    launcher = AppLauncher(args)
    try:
        record(args, launcher.device)
    except Exception:
        import traceback

        Path("/results/blend-error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
