"""Run the original modality heads on the actual common accelerated physical camera."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
def load(name,source):
    spec=importlib.util.spec_from_file_location(name,source)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
d=json.loads((ROOT/"design.json").read_text())
fast=load("fast_acquisition",RUNS/"north-star-acquisition-live-dev-v1/system.py")
prior=RUNS/"north-star-window-command-live-v1"
sys.path.insert(0,str(prior))
modal=load("frozen_command_modalities",prior/"system.py")
phase=fast.early.phase_camera
modes=d["source_modes"]
preview=set(d["preview_arms"])
original_camera=modal.ModalityCamera

class BridgeCamera(original_camera):
    def __init__(self,out,seed,arm,switch,material,receiver):
        tag=arm.removesuffix("x")
        super().__init__(out,seed,tag,switch,material,receiver)
        self.camera_phase_s=self.photon.camera_phase_s=d["camera_phase_s"][arm]
        assert self.photon.arm==modes[arm]
        assert set(self.head.channels)==({"cmd"} if tag in ("B","BP") else set(self.head.channels))

    def choose(self,lock):
        idx=len(self.photon.plan)
        center=phase.center(idx,self.camera_phase_s)
        if self.tag=="S":
            sel=phase.decide(self.head,center,self.shutter,self.receipt)
            assert abs(sel["cutoff_s"]-lock)<1e-8
            self.choices[idx]=sel
            return sel["ms"],"startup-fixed" if not sel["sensor_ready"] else self.shutter
        arm=self.photon.arm
        score=modal.proxy(self.head.predict(center,lock,arm+"_joint"))
        valid=bool(self.head.last_valid)
        active=False
        if self.receipt is not None:
            assert self.tag in ("BP","FP") and self.receipt["sim_s"]<=lock+1e-9
            packet=self.receipt["packet"]
            active=packet["yaw_rad_s"]!=0 and packet["apply_sim_s"]<=center<packet["end_sim_s"]
        auto=valid and score>=modal.THRESHOLDS[arm]["threshold"]
        ms=2 if auto or active else 8
        self.choices[idx]=dict(ms=ms,cutoff_s=lock,score_px=score,sensor_ready=valid,short_from_observed=auto,
                              plan_active=active,plan_override=active and not auto,receipt_seen=self.receipt is not None)
        return ms,"startup-fixed" if not valid else self.tag

def native_main():
    _,route,branch,arm,kind=sys.argv[1:]
    with fast.early.active_phase(d["camera_phase_s"][arm]),patch.object(modal,"ROOT",ROOT),patch.object(modal,"D",d),\
         patch.object(modal,"PREVIEW",modal.PREVIEW|preview),patch.object(modal,"ModalityCamera",BridgeCamera):
        modal.main()
    folder=ROOT/"cases"/"-".join((route,branch,arm,kind))
    for f in ("vision/camera.json","controller.json","identity.json"):
        path=folder/f
        doc=json.loads(path.read_text())
        doc.update(camera_phase_s=d["camera_phase_s"][arm],preview_available=arm in preview,optical_arm=modes[arm],
                   post_modalities=modes[arm])
        modal.base.write(path,doc)
    phase.export_clocks(folder,d["camera_phase_s"][arm])

def main():
    with patch.object(fast,"ROOT",ROOT),patch.object(fast.early.native,"main",native_main),\
         patch.object(phase.base,"WindowCamera",modal.base.WindowCamera):
        fast.main()

if __name__=="__main__":
    try: main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
