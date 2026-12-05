"""Diagnose rear-leg asymmetry with the Go2 policy at two speeds and motor limit profiles."""

import argparse
from importlib import metadata
import json
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher


ROBOTS = {"go2": ("Unitree Go2", "Isaac-Velocity-Rough-UnitreeGo2", "base", ".*_foot", 4)}
MODES = ("stock_040", "stock_060", "legacy_040")

def record(args: argparse.Namespace, device: str) -> None:
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.terrains import MeshPlaneTerrainCfg, TerrainGeneratorCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config

    robot_name, task, camera_parent, foot_pattern, foot_count = ROBOTS[args.model]
    cfg, agent_cfg = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=("physics=isaacsim_physx",)
    )
    cfg.seed = args.seed
    cfg.sim.device = device
    cfg.scene.num_envs = 1
    cfg.episode_length_s = args.duration_s + args.warmup_s + 5.0
    cfg.curriculum = None
    cfg.scene.robot.spawn.usd_path = str(args.robot)
    cfg.scene.sky_light = None
    cfg.scene.terrain.visual_material = None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(24.0, 24.0), num_rows=1, num_cols=1, seed=args.seed,
        sub_terrains={"plane": MeshPlaneTerrainCfg(proportion=1.0)},
    )
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}

    if args.legacy:
        motor_cfg = cfg.scene.robot.actuators["base_legs"]
        motor_cfg.actuator_effort_limit = 23.5
        motor_cfg.saturation_effort = 23.5
        motor_cfg.actuator_velocity_limit = 30.0

    cmd_cfg = cfg.commands.base_velocity
    cmd_cfg.heading_command = False
    cmd_cfg.rel_standing_envs = 0.0
    cmd_cfg.debug_vis = False
    cmd_cfg.resampling_time_range = (cfg.episode_length_s, cfg.episode_length_s)
    cmd_cfg.ranges.heading = None
    cmd_cfg.ranges.lin_vel_x = (args.vx, args.vx)
    cmd_cfg.ranges.lin_vel_y = (0.0, 0.0)
    cmd_cfg.ranges.ang_vel_z = (0.0, 0.0)

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=cfg), clip_actions=agent_cfg.clip_actions)
    try:
        raw_env = env.unwrapped
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
        runner.load(str(args.checkpoint), map_location=device)
        policy = runner.get_inference_policy(device=device)
        robot = raw_env.scene["robot"]
        contact = raw_env.scene["contact_forces"]
        body_index = robot.body_names.index(camera_parent)
        foot_ids, foot_names = contact.find_sensors(foot_pattern)
        if len(foot_ids) != foot_count:
            raise RuntimeError(f"Expected {foot_count} foot contact sensors, found {foot_names}")
        foot_body_ids = [robot.body_names.index(name) for name in foot_names]
        dt = raw_env.step_dt
        warmup = round(args.warmup_s / dt)
        steps = round(args.duration_s / dt)


        command = raw_env.command_manager.get_term("base_velocity")
        rear_indices = [robot.joint_names.index(name) for name in [
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
            "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
        ]]
        origin = raw_env.scene.env_origins[0].tolist()
        episodes = {}
        for reset_seed in (42, 43, 44):
            modes = ("legacy_040",) if args.legacy else ("stock_040", "stock_060")
            order = np.random.default_rng(reset_seed).permutation(modes)
            for mode in order:
                speed = 0.6 if mode == "stock_060" else 0.4
                command.cfg.ranges.lin_vel_x = (speed, speed)
                raw_env.reset(seed=reset_seed)
                observations = env.get_observations()
                samples = []
                with torch.inference_mode():
                    for step in range(1, warmup + steps + 1):
                        observations, _, done, _ = env.step(policy(observations))
                        if done.item():
                            raise RuntimeError(f"{mode} reset early with seed {reset_seed} at {step * dt:g} s")
                        if step < warmup:
                            continue
                        position = robot.data.body_link_pose_w.torch[0, body_index, :3].tolist()
                        computed = robot.actuators.computed_effort.torch[0, rear_indices]
                        applied = robot.actuators.applied_effort.torch[0, rear_indices]
                        joint_targets = robot.actuators.target_command.position.torch[0, rear_indices]
                        samples.append([
                            round(step * dt, 9), position[0] - origin[0], position[1] - origin[1],
                            robot.data.heading_w.torch[0].item(), command.command[0, 0].item(),
                            *contact.data.net_normal_forces_w.torch[0, foot_ids].norm(dim=-1).tolist(),
                            *robot.data.body_link_pose_w.torch[0, foot_body_ids, 2].tolist(),
                            *computed.tolist(), *applied.tolist(), *joint_targets.tolist(),
                        ])
                data = np.asarray(samples)
                if not np.isfinite(data).all() or len(data) != steps + 1:
                    raise RuntimeError("Invalid sample values or count")
                episodes[f"{mode}_{reset_seed}"] = data
                print(f"{mode} seed={reset_seed} rear height span mm={np.round(1000 * np.ptp(data[:, 11:13], axis=0), 1)}", flush=True)

        args.output.mkdir()
        np.savez_compressed(args.output / "trajectories.npz", **episodes)
        (args.output / "metadata.json").write_text(json.dumps({
            "task": task,
            "surface": "flat mesh",
            "physics_backend": "isaacsim_physx",
            "reset_seeds": [42, 43, 44],
            "command_vx_m_s": {"stock_040": 0.4, "stock_060": 0.6, "legacy_040": 0.4},
            "legacy_motor_model_limits": {"effort_and_stall_nm": 23.5, "velocity_rad_s": 30.0},
            "rear_joint_names": [robot.joint_names[index] for index in rear_indices],
            "sample_dt_s": dt,
            "columns": ["time_s", "x_m", "y_m", "heading_rad", "vx_command_m_s",
                        *[f"force_{name}_n" for name in foot_names],
                        *[f"height_{name}_m" for name in foot_names],
                        *[f"{signal}_{robot.joint_names[index]}" for signal in ("requested_nm", "applied_nm", "position_target_rad") for index in rear_indices]],
        }, indent=2) + "\n", encoding="utf-8")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="go2", choices=ROBOTS)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration_s", type=float, default=10.0)
    parser.add_argument("--warmup_s", type=float, default=2.0)
    parser.add_argument("--vx", type=float, default=0.4)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(visualizer=["none"])
    args = parser.parse_args()
    launcher = AppLauncher(args)
    try:
        record(args, launcher.device)
    except Exception:
        import traceback

        (args.output.parent / (args.output.name + "-traceback.txt")).write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
