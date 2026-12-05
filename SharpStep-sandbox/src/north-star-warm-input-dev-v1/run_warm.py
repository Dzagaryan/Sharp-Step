"""Opt-in comparison of pre-roll packet availability in the actual paced Go2 PhotonServo."""
from bisect import bisect_right
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

HERE=Path(__file__).resolve().parent
STAND=HERE.parents[1];WALL=HERE.parent/"north-star-wall-clock-v1"
sys.path.insert(0,str(WALL))
from tile_photon_launcher import TilePhoton,photon_paced
from render import write_json
from collect_warm import collect
s=importlib.util.spec_from_file_location("sustained_case_reference",HERE.parent/'north-star-sustained-live-v1/run_case.py')
sustained=importlib.util.module_from_spec(s);s.loader.exec_module(sustained)
MODE=os.environ['SHARPSTEP_WARM_INPUT']
if MODE not in ('warm','cold'):raise ValueError(MODE)


def digest_file(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


class InputAudit(TilePhoton):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.photon.service_free=-1.0
        self.native={k:[] for k in ("telemetry","stance","issued")}
        self.queries=[];self.uses_=[];self.maps_audit={}
        original_predict=self.photon.motion.predict
        def forecast(center,cutoff,mode):
            a=original_predict(center,cutoff,mode)
            self.queries.append((len(self.photon.plan),center,cutoff,mode,self.photon.motion.last_valid,a))
            return a
        self.photon.motion.predict=forecast
        for name,ch in self.photon.motion.channels.items():
            go=ch.get
            def get(cutoff,lags,key=name,channel=ch,func=go):
                val=func(cutoff,lags)
                indices=[bisect_right(channel.arrivals,cutoff-lag+1e-12)-1 for lag in lags]
                measured=[channel.measured[j] for j in indices];received=[channel.arrivals[j] for j in indices]
                if any(t>cutoff-lag+1e-11 for t,lag in zip(received,lags)):raise ValueError('Future telemetry or issued command')
                self.uses_.append((len(self.photon.plan),key,cutoff,list(lags),measured,received))
                return val
            ch.get=get
        original=self.photon.prepare_exposures
        def prepare(t):
            n=len(self.photon.plan)
            original(t)
            for k in range(n,len(self.photon.plan)):
                self.maps_audit[k]=self.photon.maps.get(k)
        self.photon.prepare_exposures=prepare

    def event(self,name,t,delivered,*arrays):
        self.native[name].append((t,time.monotonic(),delivered,[np.array(v,copy=True).ravel() for v in arrays]))
        if delivered:getattr(self.photon,name)(t,*arrays)

    def telemetry(self,t,*a):self.event("telemetry",t,True,*a)
    def stance(self,t,*a):self.event("stance",t,True,*a)
    def issued(self,t,*a):self.event("issued",t,True,*a)

    def lock_early(self,t):
        if self.photon.plan or t<-.005-1e-10:return
        start=time.monotonic();self.photon.prepare_exposures(t);stop=time.monotonic()
        if 0 not in self.photon.plan:raise ValueError("Could not program first exposure on its -5ms lock")
        plan=self.photon.plan[0]
        self.programmed[0]=dict(lock_s=plan['lock_s'],called_on_tick=t,wall_prepare_start=start,wall_maps_ready=stop,
          wall_camera_choice_ready=start+plan['capture_cost_ms']*.001,exposure_ms=plan['exposure_ms'],reason=plan['selection'])

    def finish(self):
        super().finish()
        arr={}
        for key,events in self.native.items():
            arr[key+'_measured_s']=np.array([v[0] for v in events])
            arr[key+'_wall_callback_s']=np.array([v[1] for v in events])
            arr[key+'_sent_to_photon']=np.array([v[2] for v in events],bool)
            arr[key+'_values']=np.stack([np.concatenate(v[3]) for v in events])
        np.savez_compressed(self.output/'native-history.npz',**arr)
        chan={n:dict(n=len(h.measured),first_measured_s=h.measured[0],first_available_s=h.arrivals[0],
            last_measured_s=h.measured[-1],last_available_s=h.arrivals[-1]) for n,h in self.photon.motion.channels.items()}
        fcast=[dict(frame=i,center_s=c,cutoff_s=cut,variant=m,valid=bool(v),max_abs_pose=float(np.max(abs(a))),
                    pose_sha256=hashlib.sha256(a.tobytes()).hexdigest()) for i,c,cut,m,v,a in self.queries]
        queries=[dict(frame=i,channel=ch,cutoff_s=t,lags_s=lags,measured_s=meas,available_s=received) for i,ch,t,lags,meas,received in self.uses_]
        maps={}
        for i,m in self.maps_audit.items():
            entries=[] if m is None else [hashlib.sha256(v.tobytes()).hexdigest() for pair in m for v in pair]
            maps[i]=dict(exists=m is not None,sha256=entries)
        # A complete independent scorer can reproduce conservative max-arrival audits from native-history.
        paths=[STAND/'runs/north-star-motion-dev-v1'/f'model-{when}-{arm}_joint.npz' for when in ('nominal','preopen') for arm in ('C','S')]
        paths+=[STAND/'runs/go2-gs-stream-benchmark-v1/fast-weights.npy',STAND/'assets/go2-rough/policy.pt']
        write_json(self.output/'causal-audit.json',dict(mode=MODE,fields=dict(telemetry=['gyro_flu3','linear_acc_flu3','joint_q12','joint_dq12','normal_forces4'],stance=['foot_xyz_body12','normal_forces4'],issued=['body_command3','actuator_targets12']),
            actual_trained_weights={str(p.relative_to(STAND)):digest_file(p) for p in paths},channels=chan,forecasts=fcast,lookups=queries,maps=maps,
            evaluation_truth_inputs=[],camera_pose_in_prehistory=False,planning_subframes_before_t0=0))


class WarmRecorder(sustained.AuditedServo):
    def pace_negative(self,t):
        if not -1.0000001<=t<0:raise ValueError(t)
        now=time.monotonic()
        if self.epoch is None:self.epoch=now-t
        wait=self.epoch+t-now
        if wait>0:time.sleep(wait)

    def prehistory_issued(self,t,body,joint):
        self.pace_negative(t)
        self.vision.event("issued",t,MODE=="warm",body,joint)

    def prehistory_sample(self,t,gyro,acc,q,dq,forces,foot):
        self.pace_negative(t)
        self.vision.event("telemetry",t,MODE=="warm",gyro,acc,q,dq,forces)
        self.vision.event("stance",t,MODE=="warm",foot,forces)
        self.vision.lock_early(t)


if __name__=="__main__":
    try:
        photon_paced.LivePhoton=InputAudit;photon_paced.PacedServo=WarmRecorder;photon_paced.collect=collect
        photon_paced.main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
