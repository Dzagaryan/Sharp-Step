"""Record one uninterrupted walk with an Isaac Lab locomotion policy."""

import argparse
import hashlib
from importlib import metadata
import json
import math
from time import monotonic, sleep
from pathlib import Path

from isaaclab.app import AppLauncher


ROBOTS = {
    "h1": ("Unitree H1", "Isaac-Velocity-Rough-H1", "torso_link", ".*ankle_link", 2),
    "go2": ("Unitree Go2", "Isaac-Velocity-Flat-UnitreeGo2", "base", ".*_foot", 4),
}
CAMERA_OFFSET_M = (0.15, 0.0, 0.15)


def record(args: argparse.Namespace, device: str) -> None:
    import omni.kit.app
    import omni.timeline
    import torch
    from export_stage import export_replay
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sim import DomeLightCfg
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.envs import ManagerBasedRLEnv
    from line_control import LineControl
    from isaaclab.sensors import ImuCfg
    from isaaclab.terrains import MeshPlaneTerrainCfg, TerrainGeneratorCfg
    from isaaclab.utils.math import quat_apply
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config

    robot_name, task, camera_parent, foot_pattern, foot_count = ROBOTS[args.model]
    preview = "kit" in args.visualizer
    if args.policy == "rough":
        task = "Isaac-Velocity-Rough-UnitreeGo2"
    cfg, agent_cfg = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=("physics=isaacsim_physx",)
    )
    cfg.seed = args.seed
    cfg.sim.device = device
    cfg.scene.num_envs = 1
    cfg.episode_length_s = args.duration_s + args.warmup_s + 5.0
    cfg.curriculum = None
    cfg.scene.robot.spawn.usd_path = str(args.robot)
    cfg.scene.sky_light = AssetBaseCfg(
        prim_path="/World/WalkingLight", spawn=DomeLightCfg(intensity=500.0)
    ) if preview else None
    cfg.scene.terrain.visual_material = None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(30.0, 30.0), num_rows=1, num_cols=1, seed=args.seed,
        sub_terrains={"plane": MeshPlaneTerrainCfg(proportion=1.0)},
    )
    cfg.scene.sharpstep_imu = ImuCfg(prim_path=f"{{ENV_REGEX_NS}}/Robot/{camera_parent}")
    # Keep the asset's default lateral mass distribution for this flat-ground demo.
    cfg.events.base_com.params["com_range"]["y"] = (0.0, 0.0)
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}

    LineControl.mode = args.line_mode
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
        centerline_y_m = raw_env.scene.env_origins[0, 1].item()
        camera_offset = torch.tensor(CAMERA_OFFSET_M, device=device)
        dt = raw_env.step_dt
        warmup = round(args.warmup_s / dt)
        steps = round(args.duration_s / dt)


        app = omni.kit.app.get_app()
        timeline = omni.timeline.get_timeline_interface()
        sim = raw_env.sim

        if preview:
            import omni.usd
            from pxr import Gf, UsdGeom

            stage = omni.usd.get_context().get_stage()
            UsdGeom.Scope.Define(stage, "/World/DistanceMarkers")
            for index, x in enumerate(range(-1, 13)):
                marker = UsdGeom.Cube.Define(stage, f"/World/DistanceMarkers/Mark{index}")
                marker.CreateSizeAttr(1.0)
                marker.AddTranslateOp().Set(Gf.Vec3d(x, -0.75, 0.008))
                marker.AddScaleOp().Set(Gf.Vec3f(0.055, 0.30, 0.012))
                marker.CreateDisplayColorAttr([(0.16, 0.27, 0.40)])

        def follow_robot() -> None:
            if not preview:
                return
            x, y, _ = robot.data.body_link_pose_w.torch[0, body_index, :3].tolist()
            sim.set_camera_view((x - 1.30, y - 1.65, 0.86), (x, y, 0.24))

        animation_poses = []

        def walk(capture: bool) -> list | None:
            rows = []
            with torch.inference_mode():
                observations = env.get_observations()
                for step in range(1, warmup + steps + 1):
                    if not app.is_running():
                        return None
                    started = monotonic()
                    observations, _, done, _ = env.step(policy(observations))
                    if step % 6 == 0:
                        follow_robot()
                    if preview:
                        sleep(max(0.0, 0.040 - (monotonic() - started)))
                    if done.item():
                        raise RuntimeError(f"The {robot_name} episode reset at t={step * dt:.3f} s")
                    if not capture or step < warmup:
                        continue

                    links = robot.data.body_link_pose_w.torch[0]
                    animation_poses.append(links.clone())
                    body_pose = links[body_index]
                    orientation = torch.nn.functional.normalize(body_pose[3:], dim=0)
                    camera_position = body_pose[:3] + quat_apply(orientation, camera_offset)
                    vx, vy, yaw_rate = raw_env.command_manager.get_command("base_velocity")[0].tolist()
                    rows.append({
                        "time_s": round(step * dt, 9),
                        "joint_position_rad": robot.data.joint_pos.torch[0].tolist(),
                        "joint_velocity_rad_s": robot.data.joint_vel.torch[0].tolist(),
                        "imu": {
                            "angular_velocity_rad_s": imu.data.ang_vel_b.torch[0].tolist(),
                            "linear_acceleration_m_s2": imu.data.lin_acc_b.torch[0].tolist(),
                        },
                        "command_body": {"vx_m_s": vx, "vy_m_s": vy, "yaw_rate_rad_s": yaw_rate},
                        "foot_contact_normal_force_world_n": contact.data.net_normal_forces_w.torch[0, foot_ids].tolist(),
                        "base_cross_track_m": body_pose[1].item() - centerline_y_m,
                        "camera_cross_track_m": camera_position[1].item() - centerline_y_m,
                        "foot_link_height_m": robot.data.body_link_pose_w.torch[0, foot_body_ids, 2].tolist(),
                        "camera_pose_world": {
                            "position_m": camera_position.tolist(),
                            "orientation_wxyz": orientation[[3, 0, 1, 2]].tolist(),
                        },
                    })
            return rows

        if preview:
            follow_robot()
            sim.pause()
            print("Go2 viewer ready. First walk starts in 12 seconds or when Play is pressed.", flush=True)
            start_at = monotonic() + 12.0
            while app.is_running() and not timeline.is_playing() and monotonic() < start_at:
                sim.render()
                sleep(0.02)
            if not app.is_running():
                return
            sim.play()
        print("Go2 walking with the loaded locomotion policy.", flush=True)
        rows = walk(capture=True)
        if rows is None:
            return
        if preview:
            sim.pause()

        with args.checkpoint.open("rb") as checkpoint:
            checkpoint_sha256 = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        with args.robot.open("rb") as model:
            model_sha256 = hashlib.file_digest(model, "sha256").hexdigest()
        info = {
            "source_kind": "isaac_lab_simulation",
            "robot": robot_name,
            "task": task,
            "terrain": "flat mesh",
            "lateral_base_com_offset_m": 0.0,
            "physics_backend": "isaacsim_physx",
            "isaaclab_version": metadata.version("isaaclab"),
            "device": device,
            "robot_sha256": model_sha256,
            "checkpoint_sha256": checkpoint_sha256,
            "seed": args.seed,
            "physics_dt_s": raw_env.physics_dt,
            "sample_dt_s": dt,
            "samples": len(rows),
            "warmup_s": warmup * dt,
            "command_vx_m_s": args.vx,
            "line_controller": args.line_mode,
            "joint_names": robot.joint_names,
            "foot_contact_normal_force_body_names": foot_names,
            "command_frame": "robot base",
            "camera_parent": camera_parent,
            "camera_position_in_parent_m": CAMERA_OFFSET_M,
            "camera_orientation_in_parent_wxyz": [1, 0, 0, 0],
            "imu_frame": camera_parent,
            "imu_acceleration": "proper acceleration, positive g against gravity at rest",
        }
        log = "\n".join(json.dumps(row, allow_nan=False) for row in rows)
        args.output.mkdir()
        (args.output / "walk.jsonl").write_text(log + "\n", encoding="utf-8")
        (args.output / "metadata.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(f"Recorded {len(rows)} synchronized samples at {1 / dt:g} Hz", flush=True)
        if not preview:
            export_replay(args.output.parent / "SharpStep-Go2-Isaac-Sim.usd", args.robot,
                          list(robot.body_names), torch.stack(animation_poses).cpu().numpy(), dt)
            return
        print("Go2 walk recorded. Press Play to repeat.", flush=True)
        while app.is_running():
            sim.render()
            if timeline.is_playing():
                sim.play()
                env.reset()
                follow_robot()
                print("Replaying the Go2 walk.", flush=True)
                walk(capture=False)
                if app.is_running():
                    sim.pause()
                    print("Replay finished. Press Play to repeat.", flush=True)
            sleep(0.02)
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=ROBOTS)
    parser.add_argument("--policy", choices=("flat", "rough"), default="flat")
    parser.add_argument("--line-mode", required=True, choices=("baseline", "yaw_trim", "yaw_pi", "lateral_pi"))
    parser.add_argument("--robot", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--duration_s", type=float, default=10.0)
    parser.add_argument("--warmup_s", type=float, default=2.0)
    parser.add_argument("--vx", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(visualizer=["none"])
    args = parser.parse_args()
    if args.policy == "rough" and args.model != "go2":
        parser.error("the rough checkpoint is for Go2")
    if not math.isfinite(args.duration_s) or args.duration_s < 0.2:
        parser.error("duration_s must be finite and at least 0.2 s")
    if not math.isfinite(args.warmup_s) or args.warmup_s < 0:
        parser.error("warmup_s must be finite and nonnegative")
    if not math.isfinite(args.vx) or not 0.0 < args.vx <= 1.0:
        parser.error("vx must be in (0, 1] m/s")
    launcher = AppLauncher(args)
    try:
        record(args, launcher.device)
    except Exception:
        import traceback

        Path("/results/preview-error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
