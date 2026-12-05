"""Run the earlier native camera unchanged apart from its actual called restoration filter."""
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
BENCH=RUNS/"north-star-readout-bench-v1"
spec=importlib.util.spec_from_file_location("early_readout_collector",RUNS/"north-star-early-phase-live-v1/system.py")
early=importlib.util.module_from_spec(spec)
spec.loader.exec_module(early)
sys.path.insert(0,str(BENCH))
import cv2
import photon_servo
from optimized import filter_rgb_exact

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    mode,route,branch,arm,kind=sys.argv[1:]
    assert mode=="live"
    phases=json.loads((ROOT/"design.json").read_text())["camera_phase_s"]
    exact=arm.endswith("x")
    function=filter_rgb_exact if exact else photon_servo.filter_rgb
    original=photon_servo.PhotonServo.restored_image
    calls=[]
    thread_info={}
    current=None
    def use_filter(raw,light,ms):
        # One finisher produces immutable enhanced RGB. Identical logging for either function.
        calls.append((current,ms))
        if not thread_info:
            thread_info.update(affinity=sorted(os.sched_getaffinity(0)),cv_threads=cv2.getNumThreads(),
                               rounding=ctypes.CDLL(None).fegetround(),light=light,shape=list(raw.shape))
        return function(raw,light,ms)
    def track_frame(self,job,gyro):
        nonlocal current
        current=job["index"]
        return original(self,job,gyro)
    native=early.native
    with patch.object(native,"ROOT",ROOT),patch.object(native,"PHASE",phases),patch.object(native,"active_phase",early.active_phase),patch.object(early.phase_camera,"PHASE",phases),patch.object(photon_servo,"filter_rgb",use_filter),patch.object(photon_servo.PhotonServo,"restored_image",track_frame):
        native.main()
    assert [i for i,ms in calls]==list(range(102))
    assert thread_info["rounding"]==0 and thread_info["cv_threads"]==1
    file=ROOT/"cases"/"-".join([route,branch,arm,kind])/"filter-evidence.json"
    file.write_text(json.dumps(dict(implementation="columns_exact" if exact else "published",
        function=function.__module__+"."+function.__name__,shared_lib_sha=digest(BENCH/"filter.so"),
        filter_source_sha=digest(BENCH/"optimized.py") if exact else digest(RUNS.parent/"control_gs/photon_restore.py"),
        controller_cpu=sorted(os.sched_getaffinity(0)),filter_thread=thread_info,calls=calls))+"\n")

if __name__=="__main__":
    try: main()
    except Exception:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
