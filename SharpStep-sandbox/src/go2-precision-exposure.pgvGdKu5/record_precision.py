"""Record paired Go2 precision exposure trajectories at 200 Hz."""

import argparse
from importlib import metadata
import json
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher


ROBOTS = {"go2": ("Unitree Go2", "Isaac-Velocity-Rough-UnitreeGo2", "base", ".*_foot", 4)}

def record(args: argparse.Namespace, device: str) -> None:
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.envs import ManagerBasedRLEnv
    from line_control import LineControl
    from isaaclab.sensors import ImuCfg
    from isaaclab.terrains import MeshPlaneTerrainCfg, TerrainGeneratorCfg
    from isaaclab.utils.math import quat_apply
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config

    robot_name, task, camera_parent, foot_pattern, foot_count = ROBOTS[args.model]
    cfg, agent_cfg = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=("physics=isaacsim_physx",)
    )
    cfg.seed = args.seed
    cfg.sim.device = device
    cfg.scene.num_envs = args.environments
    cfg.episode_length_s = args.duration_s + args.warmup_s + 5.0
    cfg.curriculum = None
    cfg.scene.robot.spawn.usd_path = str(args.robot)
    cfg.scene.sky_light = None
    cfg.scene.terrain.visual_material = None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(30.0, 30.0), num_rows=1, num_cols=1, seed=args.seed,
        sub_terrains={"plane": MeshPlaneTerrainCfg(proportion=1.0)},
    )
    cfg.scene.sharpstep_imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/base")
    cfg.events.base_com.params["com_range"]["y"] = (0.0, 0.0)
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}

    cmd_cfg = cfg.commands.base_velocity
    cmd_cfg.class_type = LineControl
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
        imu = raw_env.scene["sharpstep_imu"]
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
        physics_dt = raw_env.physics_dt
        ticks = np.arange(round(args.warmup_s / physics_dt), (warmup + steps) * cfg.decimation + 1)
        camera_offset = torch.tensor([0.15, 0.0, 0.15], device=device).expand(args.environments, 3)
        original_update = raw_env.scene.update

        for reset_seed in args.reset_seeds:
            for mode in np.random.default_rng(reset_seed).permutation(args.modes):
                command.mode = str(mode)
                raw_env.reset(seed=reset_seed)
                observations = env.get_observations()
                frames = []
                reset = torch.zeros(args.environments, dtype=torch.bool, device=device)
                tick = 0

                def update_and_record(dt):
                    nonlocal tick
                    original_update(dt)
                    if abs(dt - physics_dt) > 1e-9:
                        raise ValueError("Recorder must run at each PhysX tick")
                    tick += 1
                    if tick < ticks[0]:
                        return
                    bodies = robot.data.body_link_pose_w.torch
                    pose = bodies[:, body_index]
                    rot = torch.nn.functional.normalize(pose[:, 3:], dim=-1)
                    camera = pose[:, :3] + quat_apply(rot, camera_offset)
                    frames.append(torch.cat((
                        camera, rot[:, [3, 0, 1, 2]],
                        imu.data.ang_vel_b.torch, imu.data.lin_acc_b.torch,
                        robot.data.joint_pos.torch, robot.data.joint_vel.torch,
                        contact.data.net_normal_forces_w.torch[:, foot_ids].norm(dim=-1),
                        bodies[:, foot_body_ids, 2], pose[:, 1:2] - raw_env.scene.env_origins[:, 1:2],
                        command.command,
                    ), dim=-1))

                raw_env.scene.update = update_and_record
                try:
                    with torch.inference_mode():
                        for _ in range(warmup + steps):
                            observations, _, terminated, _ = env.step(policy(observations))
                            reset |= terminated.bool()
                            if frames:
                                frames[-1][:, -3:].copy_(command.command)
                finally:
                    raw_env.scene.update = original_update

                if tick != ticks[-1] or len(frames) != len(ticks):
                    raise ValueError("Incorrect number of physics samples")
                keep = ~reset.cpu().numpy()
                stack = torch.stack(frames).cpu().numpy().transpose(1, 0, 2)[keep]
                if not np.isfinite(stack).all():
                    raise ValueError("Nonfinite telemetry")
                folder = args.output / f"{reset_seed}-{mode}" / "data"
                folder.mkdir(parents=True)
                first_foot = 13 + 2 * len(robot.joint_names)
                np.savez_compressed(
                    folder / "trajectories.npz", time_s=(ticks - ticks[0]) * physics_dt,
                    camera_position_m=stack[..., :3], camera_orientation_wxyz=stack[..., 3:7],
                    imu=stack[..., 7:13], joints=stack[..., 13:first_foot],
                    contacts_n=stack[..., first_foot:first_foot + 4],
                    foot_height_m=stack[..., first_foot + 4:first_foot + 8],
                    base_cross_track_m=stack[..., -4], command=stack[..., -3:],
                )
                (folder / "metadata.json").write_text(json.dumps({
                    "seed": reset_seed, "mode": str(mode), "initial_scene_seed": args.seed,
                    "robot": robot_name, "task": task, "surface": "flat mesh",
                    "sample_dt_s": physics_dt, "controller_dt_s": dt, "warmup_s": args.warmup_s,
                    "camera_offset_m": [0.15, 0.0, 0.15], "camera_axes": "x forward, y left, z up",
                    "joint_names": robot.joint_names, "foot_names": foot_names,
                    "runs": [{"profile": "steady", "environment_index": int(index)} for index in np.flatnonzero(keep)],
                    "reset_environments": np.flatnonzero(~keep).tolist(),
                }, indent=2) + "\n", encoding="utf-8")
                print(f"Recorded seed {reset_seed}, {mode}: {int(keep.sum())}/{len(keep)} complete", flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(visualizer=["none"])
    args = parser.parse_args()
    spec = json.loads(Path(__file__).with_name("protocol.json").read_text())
    args.model = "go2"
    args.reset_seeds = spec["reset_seeds"]
    args.modes = spec["modes"]
    args.seed = spec["initial_scene_seed"]
    args.environments = spec["environments_per_seed"]
    args.warmup_s = spec["warmup_s"]
    args.duration_s = spec["recorded_s"]
    args.vx = spec["command_vx_m_s"]
    launcher = AppLauncher(args)
    try:
        record(args, launcher.device)
    except Exception:
        import traceback

        (args.output.parent / "record-error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
