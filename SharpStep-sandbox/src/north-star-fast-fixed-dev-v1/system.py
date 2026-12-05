"""Shared fast acquisition and identical PRE with a true RAW or Photon digital output."""
from contextlib import ExitStack
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
sp=importlib.util.spec_from_file_location("frozen_fast_camera",RUNS/"north-star-acquisition-live-dev-v1/system.py")
fast=importlib.util.module_from_spec(sp)
sp.loader.exec_module(fast)
phase=fast.early.phase_camera
from shot_readout import PreparedTileNoise
from radiance import accelerated_groups
d=json.loads((ROOT/"design.json").read_text())
sha=lambda arr:hashlib.sha256(arr).hexdigest()


class FixedCamera(phase.PhaseCamera):
    def __init__(self,out,seed,arm,switch,kind,receiver):
        super().__init__(out,seed,arm,switch,kind,receiver)
        ms=d["exposure_ms"][arm]
        self.shutter="S" if ms is None else f"F{ms}"
        if arm in d["raw_arms"]:
            self.photon.kind="photon_raw"
        assert self.photon.restoration.endswith("_pre") and self.photon.arm=="S"

    def choose(self,lock):
        if self.shutter=="S":
            return super().choose(lock)
        i=len(self.photon.plan)
        choice=phase.decide(self.head,phase.center(i,self.camera_phase_s),self.shutter,None)
        assert abs(choice["cutoff_s"]-lock)<1e-8
        self.choices[i]=choice
        return choice["ms"],"fixed"


def main():
    mode,route,branch,arm,kind=sys.argv[1:]
    assert mode=="live" and [route,branch,arm,kind] in d["order"]
    cameras=[];linear=[];post=[];filters=[];thread={}
    class Noise(PreparedTileNoise):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);cameras.append(self)
        def acquire(self,arr,index,ms):
            assert not arr.flags.writeable and arr.dtype.name=="float64"
            linear.append((index,ms,arr))
            return super().acquire(arr,index,ms)
    original=fast.photon_servo.PhotonServo.restored_image
    current=None
    def restore(head,job,gyro):
        nonlocal current
        current=job["index"]
        if not thread:
            thread.update(cpu=sorted(os.sched_getaffinity(0)),cv_threads=fast.cv2.getNumThreads(),
                          rounding=ctypes.CDLL(None).fegetround(),shape=list(job["raw"].shape))
        plan=head.plan[current]
        maps_ready=head.maps.get(current) is not None
        image=original(head,job,gyro)
        post.append([current,head.exposure_ms(current),head.kind,plan["pose"] is not None,maps_ready,image is job["raw"]])
        return image
    def filt(raw,light,ms):
        filters.append([current,ms]);return fast.filter_rgb_exact(raw,light,ms)
    native=fast.early.native
    with ExitStack() as stack:
        for mod,attr,v in ((phase,"PHASE",d["camera_phase_s"]),(native,"PHASE",d["camera_phase_s"]),
             (native,"ROOT",ROOT),(native,"active_phase",fast.early.active_phase),(native,"PhaseCamera",FixedCamera),
             (fast.tile_photon_launcher,"TileNoise",Noise),(fast.photon_servo,"filter_rgb",filt),
             (fast.photon_servo.PhotonServo,"restored_image",restore)):
            stack.enter_context(patch.object(mod,attr,v))
        witness=stack.enter_context(accelerated_groups(phase.base.WindowCamera))
        native.main()
    assert len(cameras)==1 and [i for i,ms,arr in linear]==list(range(102))
    assert [[i,ms] for i,ms,*_ in post]==[[i,ms] for i,ms,_ in linear]
    assert filters==([] if arm in d["raw_arms"] else [[i,ms] for i,ms,_ in linear])
    assert all(row[-1]==(arm in d["raw_arms"]) for row in post)
    folder=ROOT/"cases"/"-".join((route,branch,arm,kind))
    for file in ("vision/camera.json","controller.json"):
        path=folder/file
        doc=json.loads(path.read_text())
        doc.update(policy=arm,restoration="raw" if arm in d["raw_arms"] else "Photon S",post_modalities="RAW" if arm in d["raw_arms"] else "S",
                   pre_map_modality="S",fixed_exposure_ms=d["exposure_ms"][arm])
        phase.base.write(path,doc)
    evidence=dict(radiance=witness,shot_class="shot_readout.PreparedTileNoise",shot_timing=cameras[0].records,post_calls=post,
                  filter_calls=filters,post_thread=thread,controller_cpu=sorted(os.sched_getaffinity(0)),
                  filter_binary_sha=sha((fast.FILTER/"filter.so").read_bytes()),linear_sha256=[sha(arr) for _,_,arr in linear])
    phase.base.write(folder/"acquisition-evidence.json",evidence)

if __name__=="__main__":
    try:main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
