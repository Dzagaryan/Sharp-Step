"""Send a compensated or reference visual target to the native Go2 actor on each real callback."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=HERE.parents[1]/"sharpstep-campaign-20261128/live-prototype"
sys.path.insert(0,str(HERE.parent/"target-at-tick"))
import replay
spec=importlib.util.spec_from_file_location("earlier_native",OLD/"live.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
live_instance=None


def install(mode):
    class AtAct(base.install("Photon")):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            global live_instance
            live_instance=self
            self.xy={}
            self.source_id=None
            self.prior_id=None
            self.clock=[]
            self.gyro_rates=[]
            self.steering=None
            self.writes=[]
            self.pose_log=[]

        def sample(self,t,pos,quat,gyro):
            self.pose_log.append((t,np.array(pos),np.array(quat)))
            super().sample(t,pos,quat,gyro)

        def telemetry(self,t,gyro,acc,*rest):
            self.clock.append(t)
            self.gyro_rates.append(np.array(gyro, dtype=float))
            super().telemetry(t,gyro,acc,*rest)

        def restored_image(self,job,gyro):
            photo=super().restored_image(job,gyro)
            self.xy[job["index"]]=replay.detect(photo)
            return photo

        def steer(self,t,base_yaw):
            raw_yaw=super().steer(t,base_yaw)
            if self.awaiting_apply is not None:
                i=self.awaiting_apply["frame_id"]
                if self.xy[i] is not None and self.source_id!=i:
                    self.prior_id,self.source_id=self.source_id,i
            source=self.source_id
            start=time.perf_counter_ns()
            u=None
            if source is not None:
                center=(source+.5)/30
                uv=self.xy[source]
                assert t>=center
                prior=self.prior_id
                old=(prior+.5)/30 if prior is not None else None
                previous=self.xy[prior] if prior is not None else None
                if mode=="gyro_visual":
                    begin=old if old is not None else center
                    left=max(0,np.searchsorted(self.clock,begin,side="right")-1)
                    times=np.asarray(self.clock[left:])
                    rates=np.asarray(self.gyro_rates[left:])
                    if len(times) and times[-1]>t+1e-9:
                        raise ValueError("Future gyro in controller")
                    point=replay.warp(uv,center,t,times,rates)
                    if prior is not None:
                        point+=(uv-replay.warp(previous,old,center,times,rates))*((t-center)/(center-old))
                    u=float(point[0])
                elif mode=="visual" and prior is not None:
                    u=float(uv[0]+(uv[0]-previous[0])*(t-center)/(center-old))
                else:
                    u=float(uv[0])
                raw_yaw=float(replay.yaw(u))
                self.last_yaw=raw_yaw
            self.steering=dict(t=float(t),frame=source,u=u,yaw=raw_yaw,
                               latest_gyro_s=self.clock[-1] if self.clock else None,
                               correction_ns=time.perf_counter_ns()-start)
            return raw_yaw

        def applied(self,t,yaw,action):
            super().applied(t,yaw,action)
            if self.steering is not None:
                row=dict(self.steering)
                if abs(yaw-row["yaw"])>1e-5:
                    raise ValueError(f"Unexpected applied yaw {t=} {yaw=} {row=}")
                if abs(t-row["t"])>1e-6:
                    raise ValueError(f"Wrong steering tick {t=} {row=}")
                issue,_,joints=self.last_issue
                assert issue==t and action.shape==joints.shape==(12,)
                row.update(apply_s=float(t),yaw_applied=float(yaw),host_apply_ns=time.perf_counter_ns(),
                           target_hash=hashlib.sha256(np.ascontiguousarray(joints).tobytes()).hexdigest())
                self.writes.append(row)

        def save_pointing(self, status):
            self.output.mkdir(parents=True,exist_ok=True)
            if self.pose_log:
                times,positions,quats=zip(*self.pose_log)
                np.savez_compressed(self.output/"callback-poses.npz",time_s=np.array(times),position=np.array(positions),
                                    quat=np.array(quats),origins=self.origins,rotations=self.orientations,
                                    frame_x=self.target_centers)
            (self.output/"pointing.json").write_text(json.dumps(
                dict(mode=mode,status=status,writes=self.writes),allow_nan=False,indent=1)+"\n")

        def finish(self):
            super().finish()
            self.save_pointing("complete")
    return AtAct


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["hold","visual","gyro_visual"],required=True)
    parser.add_argument("--clip",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--design",type=Path,default=HERE/"design.json")
    parser.add_argument("--arm",default="fixed20-photon")
    parser.add_argument("--assets",type=Path,default=ROOT/"assets/go2-rough")
    args=parser.parse_args()
    try:
        with patch.object(base.photon_servo,"PhotonServo",install(args.mode)):
            app=base.native_servo.run(args)
    except BaseException as error:
        if isinstance(error,RuntimeError) and "Unexpected reset at simulator step" in str(error) and live_instance is not None:
            live_instance.save_pointing(str(error))
            traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(0)
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
