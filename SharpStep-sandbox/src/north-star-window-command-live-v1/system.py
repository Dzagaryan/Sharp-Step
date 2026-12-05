"""One randomized live comparison with strictly separated optical signal capabilities."""
import argparse
import importlib.util
from importlib import import_module
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"north-star-window-live-v1"
spec=importlib.util.spec_from_file_location("window_system_base",BASE/"system.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from fit import create,proxy
from heads import WEIGHTS
THRESHOLDS=json.loads((ROOT/"thresholds.json").read_text())["heads"]
D=json.loads((ROOT/"design.json").read_text())
PREVIEW={"P","BP","AP","FP"}

class ModalityCamera(base.WindowCamera):
    def __init__(self,out,seed,arm,switch,material,receiver):
        self.tag=arm
        super().__init__(out,seed,"C" if arm in PREVIEW else "S",switch,material,receiver)
        optical={"S":"S","P":"S","B":"B","BP":"B","AP":"A","FP":"C"}[arm]
        if optical!="S":
            self.head=create(optical)
            ph=self.photon
            ph.motion=self.head
            ph.arm=optical
            ph.capture="motion_"+optical.lower()
            ph.kind="photon_"+optical.lower()
            ph.restoration="fusion_pre"
            ph.restoration_mode=optical+"_joint"
            ph.source_sha256[(WEIGHTS/f"forty-{optical}.npz").name]=THRESHOLDS[optical]["weight_sha"]

    def choose(self,lock):
        if self.tag in ("S","P"):
            return super().choose(lock)
        i=len(self.photon.plan);center=(i+.5)/30
        arm=self.photon.arm
        estimate=proxy(self.head.predict(center,lock,arm+"_joint"))
        valid=bool(self.head.last_valid)
        scheduled=False
        if self.receipt is not None:
            assert self.tag in PREVIEW and self.receipt["sim_s"]<=lock+1.e-9
            p=self.receipt["packet"]
            scheduled=p["yaw_rad_s"]!=0 and p["apply_sim_s"]<=center<p["end_sim_s"]
        base_short=valid and estimate>=THRESHOLDS[arm]["threshold"]
        ms=2 if base_short or scheduled else 8
        self.choices[i]=dict(ms=ms,cutoff_s=lock,score_px=estimate,sensor_ready=valid,short_from_observed=base_short,
                             plan_active=scheduled,plan_override=scheduled and not base_short,receipt_seen=self.receipt is not None)
        return ms,"startup-fixed" if not valid else self.tag

def main():
    p=argparse.ArgumentParser()
    for k in ("mode","route","branch","arm","stimulus"):p.add_argument(k)
    a=p.parse_args()
    assert a.mode=="live" and [a.route,a.branch,a.arm,a.stimulus] in D["order"]
    s=next(q for q in D["clips"] if q["clip_id"]==a.route)
    out=ROOT/"cases"/("-".join([a.route,a.branch,a.arm,a.stimulus]))
    if (out/"identity.json").exists():raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    base.write(out/"identity.json",dict(route=a.route,branch=a.branch,arm=a.arm,stimulus=a.stimulus,seed=s["seed"],scene_seed=s["scene_seed"]))
    base.live.native.D=dict(D,speed_m_s=s["speed"])
    bus=base.Bus(D["branches"][a.branch],"C" if a.arm in PREVIEW else "S")
    receiver=(lambda t:bus.receive("observer",t)) if a.arm in PREVIEW else None
    import cv2
    cv2.setNumThreads(1)
    base.live.scene_v2.install_renderer()
    camera=ModalityCamera(out/"vision",s["scene_seed"],a.arm,s["signal_s"],a.stimulus,receiver)
    rec=base.WindowRecorder(camera,base.ForwardController(lambda:camera.first_stop,0),out,bus)
    from isaaclab.app import AppLauncher
    runtime=AppLauncher(headless=True,device="cpu")
    import torch
    torch.set_num_threads(1)
    envs=import_module("isaaclab.envs");factory=envs.ManagerBasedRLEnv
    def create_env(cfg):
        base.live.scene_v2.add_colliders(cfg)
        rec.env=factory(cfg)
        return rec.env
    with patch.object(envs,"ManagerBasedRLEnv",create_env):
        base.collect.collect(SimpleNamespace(clip=a.route,output=out/"physics",assets=base.PROJECT/"assets/go2-rough",design=ROOT/"design.json"),rec)
    rec.finish(s,"go" if a.stimulus=="go" else "d0")
    for folder,file in [(out,"controller.json"),(out/"vision","camera.json")]:
        path=folder/file;doc=json.loads(path.read_text())
        doc.update(assignment=a.arm,arm=a.arm,branch=a.branch,material=a.stimulus,restoration="Photon "+camera.photon.arm,
                   preview_available=a.arm in PREVIEW,post_modalities=camera.photon.arm)
        base.write(path,doc)
    base.write(out/"bus.json",dict(roles=sorted(bus.channels),events=bus.events))
    for ch in bus.channels.values():ch.close()

if __name__=="__main__":
    try:main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
