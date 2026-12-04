"""Run one development treatment of image-controlled Go2 locomotion in Isaac Sim."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from motions_isaac import STAND, collect

def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--clip", default="01")
    parser.add_argument("--assets", default=STAND / "assets/go2-rough", type=Path)
    parser.add_argument("--mode", choices=["raw", "disabled", "sensor", "sensor_wait25", "commands", "fusion"], required=True)
    parser.add_argument("--extra-delay-ms", type=float, default=0)
    parser.add_argument("--imu-hz", type=float, default=10)
    parser.add_argument("--imu-delay-ms", type=float, default=20)
    parser.add_argument("--probe-frame", type=int)
    parser.add_argument("--probe-min-age-ms", type=float, default=0)
    parser.add_argument("--trace-only", action="store_true")
    parser.add_argument("--capture", choices=["fixed2","fixed8","fixed16","fixed20","sensor","fusion","motion_s","motion_c"])
    parser.add_argument("--restoration", choices=["raw","sensor_live","fusion_live","sensor_pre","fusion_pre","photon","photon_raw","photon_s","photon_c"])
    parser.add_argument("--light", type=int, choices=[100,1000,10000], default=1000)
    args = parser.parse_args()
    root = args.output.resolve()
    if (root / "vision/controller.json").exists() or (root / "physics").exists():
        raise FileExistsError(root)
    if not (0 < args.imu_hz <= 200 and min(args.imu_delay_ms, args.extra_delay_ms) >= 0):
        raise ValueError("Invalid delivery schedule")
    spec = json.loads(args.design.read_text())
    route = next(r for r in spec["clips"] if r["clip_id"] == args.clip)
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, device="cpu")
    from visual_servo import ServoVision
    common = (root / "vision",route["scene_seed"],args.mode,spec["frames"],args.imu_hz,
              args.imu_delay_ms,args.extra_delay_ms,spec["subframes"],args.probe_frame,args.probe_min_age_ms,
              args.trace_only)
    if args.capture or args.restoration:
        if not args.capture or not args.restoration or args.imu_hz != 10 or args.imu_delay_ms != 20:
            raise ValueError("Set both active options, with the registered 10 Hz / 20 ms IMU")
        if args.restoration.startswith("photon"):
            from photon_servo import PhotonServo
            cls = PhotonServo
        else:
            from active_servo import ActiveServoVision
            cls = ActiveServoVision
        vision = cls(*common,capture=args.capture,restoration=args.restoration,light=args.light)
    else:
        vision = ServoVision(*common)
    args.output = root / "physics"
    collect(args, vision)
    vision.finish()
    print(f"VISUAL_SERVO {args.mode} {len(vision.rows)} captured, {len(vision.applied_rows)} used", flush=True)
    return app

if __name__ == "__main__":
    try:
        main_app = main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
