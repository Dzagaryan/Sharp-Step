"""Inject only the GS20 RGB restoration into the native Go2 control experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODELS = ROOT / "runs/gs20-estimated-motion-training-v1"
sys.path[:0] = [str(ROOT / "control_gs"), str(MODELS)]

import native_servo
import photon_servo
from photon_restore import filter_rgb

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def install(mode):
    class Live(photon_servo.PhotonServo):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.startup_exposure = 20
            self.kind = mode
            self.prior = None
            self.host_centers = {}
            self.host_raw = {}
            self.decodes = []
            self.actuations = []
            self.last_issue = None
            if mode != "Photon":
                from restore_selective import SelectiveRestorer, mean_rgb_change
                from study import cal
                self.model = SelectiveRestorer()
                self.cal, self.delta = cal, mean_rgb_change
            import torch
            torch.set_num_threads(3)

        def sample(self,t,*state):
            i = self.next_frame
            if i < self.frame_count and t + 1e-9 >= (i + .5)/30 and i not in self.host_centers:
                self.host_centers[i] = (time.perf_counter_ns(),float(t))
            super().sample(t,*state)

        def process(self,index,center,raw):
            self.host_raw[index] = time.perf_counter_ns()
            super().process(index, center, raw)

        def restored_image(self,job,gyro):
            start = time.perf_counter_ns()
            i, raw = job["index"], job["raw"]
            assert self.exposure_ms(i) == 20 and raw.shape == (216,384,3)
            change = self.delta(raw,self.prior) if mode != "Photon" and self.prior is not None else None
            self.prior = raw
            active = change is not None and change > 4.
            pose = None
            valid = None
            if active:
                pose = self.motion.predict(job["center"],job["cutoff"],mode=mode+"_joint")
                valid = bool(self.motion.last_valid)
                out = self.cal.apply(self.model.net,self.model.reg,raw,pose,True)
            else:
                out = filter_rgb(raw,1000,20)
            stop = time.perf_counter_ns()
            assert out.shape == raw.shape and out.dtype == np.uint8
            self.decodes.append(dict(frame_id=i,start_ns=start,stop_ns=stop,active=active,change=change,
                                     history_valid=valid,pose=None if pose is None else pose.tolist()))
            return out

        def issued(self,t,body,joints):
            self.last_issue = (t,np.array(body),np.array(joints))
            super().issued(t,body,joints)

        def applied(self,t,yaw,action):
            host = time.perf_counter_ns()
            row = self.awaiting_apply
            super().applied(t,yaw,action)
            if row is None:
                return
            i = row["frame_id"]
            ts,body,target = self.last_issue
            assert ts == t and target.shape == action.shape == (12,) and abs(body[2]-yaw)<1e-6
            self.actuations.append(dict(frame_id=i,application_s=t,host_application_ns=host,
                                        raw_actor=action.tolist(),raw_sha256=digest(action),
                                        body=body.tolist(),target_rad=target.tolist(),target_sha256=digest(target)))

        def finish(self):
            super().finish()
            obj = dict(mode=mode,clock="monotonic perf_counter_ns on same process, unpaced",
                       affinity=sorted(os.sched_getaffinity(0)),centers=self.host_centers,
                       raw_ready=self.host_raw,decodes=self.decodes,actuations=self.actuations)
            (self.output / "integration.json").write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    return Live

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",required=True,choices=["Photon","C","S"])
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--design",type=Path,default=HERE/"design.json")
    p.add_argument("--clip",default="01")
    p.add_argument("--arm",default="fixed20-photon")
    p.add_argument("--assets",type=Path,default=ROOT/"assets/go2-rough")
    args=p.parse_args()
    try:
        with patch.object(photon_servo,"PhotonServo",install(args.mode)):
            launcher=native_servo.run(args)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
