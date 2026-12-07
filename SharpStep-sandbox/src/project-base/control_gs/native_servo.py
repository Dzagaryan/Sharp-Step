"""Record actual images, native IMU, and actions with independently configured PhysX rate."""
from collections import deque
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

from motions_isaac import STAND,collect


class NominalObserver:
    """Give the trained predictors their original 200 Hz source; the camera gets every pose."""
    def __init__(self,vision):
        self.vision=vision

    def __getattr__(self,name):
        return getattr(self.vision,name)

    def telemetry(self,t,*data):
        if hasattr(self.vision,"telemetry") and abs(t*200-round(t*200))<1e-7:
            self.vision.telemetry(t,*data)

    def stance(self,t,*data):
        if hasattr(self.vision,"stance") and abs(t*200-round(t*200))<1e-7:
            self.vision.stance(t,*data)


def run(args):
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device="cpu")
    from isaaclab_tasks.manager_based.locomotion.velocity.config.go2 import rough_env_cfg
    from visual_servo import ServoVision
    from photon_servo import PhotonServo
    d=json.loads(args.design.read_text())
    hz=d["sample_hz"]
    class Native(rough_env_cfg.UnitreeGo2RoughEnvCfg_PLAY):
        def __post_init__(self):
            super().__post_init__()
            self.sim.dt=1/hz
            self.decimation=hz//d["control_hz"]
            self.sim.render_interval=self.decimation
            self.scene.contact_forces.update_period=self.sim.dt
            self.scene.height_scanner.update_period=self.sim.dt*self.decimation
    clip=next(c for c in d["clips"] if c["clip_id"]==args.clip)
    root=args.output
    if args.arm.endswith("-native"):
        mode="sensor" if args.arm=="immediate-native" else "sensor_wait25"
        v=ServoVision(root/"vision",clip["scene_seed"],mode,d["frames"],imu_hz=hz,imu_delay_ms=0,subframes=d["subframes"])
    else:
        cap,post=args.arm.split("-")
        post="photon_raw" if post=="raw" else post
        v=PhotonServo(root/"vision",clip["scene_seed"],"sensor",d["frames"],subframes=d["subframes"],capture=cap,restoration=post,light=1000)
    v.poses=deque(maxlen=round(.09*hz)+2)
    args.output=root/"physics"
    with patch.object(rough_env_cfg,"UnitreeGo2RoughEnvCfg_PLAY",Native):
        collect(args,NominalObserver(v))
    v.finish()
    return app

if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--design",required=True,type=Path);p.add_argument("--clip",required=True)
    p.add_argument("--arm",required=True);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--assets",type=Path,default=STAND/"assets/go2-rough")
    try:
        launcher=run(p.parse_args())
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
