"""Run exactly one registered physical assignment using native actuator and body recorders."""
import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent;PROJECT=RUNS.parent
DEV=RUNS/"north-star-visual-stop-dev-v1";D=json.loads((ROOT/"design.json").read_text())
sys.path[:0]=[str(ROOT),str(DEV),str(PROJECT/"control_gs"),str(RUNS/"north-star-collider-scene-dev-v1")]
import native
import optical
from mixture import MixtureDetector
import scene_v2

class PhysicsRecorder(native.Recorder):
    def applied(self,t,yaw,raw):
        super().applied(t,yaw,raw)
        z=self.events[-1]
        if z[6]==-2:
            assert self.stop_write is None and z[3][0]==0
            self.stop_write=dict(native_s=t,host_monotonic_s=z[1],frame_id=-2,source="event_clock",
              actor_sha256=native.sha(raw),joint_sha256=native.sha(z[4]),observed_forward_m_s=float(z[3][0]))

class IdealForward(native.ForwardController):
    def __init__(self,event):
        self.event=event;self.available=None
        super().__init__(lambda:self.available,0)
    def forward(self,t,scheduled):
        if self.available is None and t>=self.event-1e-10:
            self.available=dict(frame_id=-2,source="event_clock",first_eligible_native_s=t,event_s=self.event)
        return super().forward(t,scheduled)

def main():
    p=argparse.ArgumentParser();p.add_argument('--clip',required=True);p.add_argument('--arm',choices=D["arms"],required=True)
    args=p.parse_args();assert [args.clip,args.arm] in D["order"]
    spec=next(x for x in D["clips"] if x["clip_id"]==args.clip)
    mode=args.arm;signal="go" if mode.endswith("go") else "stop"
    folder=ROOT/"cases"/(args.clip+"-"+mode);(folder/"vision").mkdir(parents=True,exist_ok=True)
    assert not (folder/"controller.json").exists()
    scene_v2.install_renderer();native.D=D
    if mode.startswith("mixture"):optical.detect=MixtureDetector()
    camera=optical.StopCamera(seed=spec["scene_seed"],decision=signal,switch_s=spec["signal_s"],output=folder/"vision")
    controller=IdealForward(spec["signal_s"]) if mode=="idealstop" else native.ForwardController(lambda:camera.first_stop,0)
    log=PhysicsRecorder(camera,controller,folder)
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    envs=importlib.import_module("isaaclab.envs");import stop_collect
    factory=envs.ManagerBasedRLEnv
    def create_env(cfg):
        scene_v2.add_colliders(cfg);log.env=factory(cfg)
        return log.env
    with patch.object(envs,"ManagerBasedRLEnv",side_effect=create_env):
        stop_collect.collect(SimpleNamespace(clip=args.clip,output=folder/"physics",assets=PROJECT/"assets/go2-rough",design=ROOT/"design.json"),log)
    log.finish(spec,"go" if signal=="go" else ("d0"))
    for dest in (folder/"vision/camera.json",folder/"controller.json"):
        obj=json.loads(dest.read_text());obj["assignment"]=mode
        if dest.name=="controller.json":
            obj["arm"]=mode;obj["decision_source"]="event_clock" if mode=="idealstop" else "delivered_rgb"
        else:
            import hashlib
            obj["rgb_detector"]="mixture" if mode.startswith("mixture") else "standard"
            if mode.startswith("mixture"):obj["source_sha256"]["mixture.py"]=hashlib.sha256((ROOT/"mixture.py").read_bytes()).hexdigest()
        dest.write_text(json.dumps(obj,separators=(",",":"),allow_nan=False)+"\n")
    print("complete",args.clip,args.arm,flush=True)
if __name__=="__main__":
    import traceback,os
    try:main()
    except BaseException:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
