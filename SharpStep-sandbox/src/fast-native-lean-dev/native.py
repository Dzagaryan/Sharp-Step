"""Actual PhysX integration at a chosen step size, with a camera and real 50 Hz actuation."""
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
fixed=load("native_exact_fixed_readout",RUNS/"north-star-fast-fixed-dev-v1/system.py")
phase=fixed.phase
base=phase.base
read=lambda p:json.loads(p.read_text())
from lean_collect import collect as ORIGINAL_COLLECT

class ClockWitness:
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.native_ticks=[]
    def record_native(self,t):
        imu=self.env.scene["sharpstep_imu"]
        self.native_ticks.append((t,self.env.sim.current_time_step_index,imu._timestamp[0].item(),imu._timestamp_last_update[0].item(),imu._dt))
    def finish(self,*args,**kwargs):
        super().finish(*args,**kwargs)
        ticks,steps,clock,latest,delta=np.asarray(self.native_ticks).T
        np.savez(self.out/"native-clock.npz",relative_s=ticks,physics_steps=steps,imu_clock_s=clock,imu_measurement_s=latest,imu_dt_s=delta)


class PreciseRecorder(ClockWitness,base.WindowRecorder):
    def telemetry(self,t,*values):
        # All three registered measurement streams have an arrival callback on the 100 Hz grid.
        # When the clock is 500 or 1000 Hz retain the actual native value coinciding with that grid.
        if abs(round(t*100)-t*100)<1e-8:
            super().telemetry(t,*values)
    def sample(self,t,p,q,gyro):
        self.record_native(t)
        if self.epoch is None:
            self.world.append(base.live.scene_v2.capture_physx_witness(self.env,t,p,q))
            self.epoch=time.monotonic()-t
        slack=self.epoch+t-time.monotonic()
        if slack>0:time.sleep(slack)
        self.ticks.append((t,time.monotonic()))
        self.camera.sample(t,p,q,None)
        if abs(t-3.48)<1e-8:
            self.world.append(base.live.scene_v2.capture_physx_witness(self.env,t,p,q))


class Dose(ClockWitness,base.ClockRecorder):
    def sample(self,t,p,q,gyro):
        self.record_native(t)
        if abs(t)<1e-8 or abs(t-3.48)<1e-8:
            self.world.append(base.live.scene_v2.capture_physx_witness(self.env,t,p,q))


class Camera(phase.PhaseCamera):
    def __init__(self,out,seed,arm,switch,kind,receiver):
        super().__init__(out,seed,arm,switch,kind,receiver)
        if arm in ("F2x","R2x"):
            self.shutter="F2"
        if arm=="R2x":self.photon.kind="photon_raw"
        assert self.photon.restoration.endswith("_pre") and self.photon.arm=="S"
    def choose(self,lock):
        if self.shutter!="F2":return super().choose(lock)
        i=len(self.photon.plan)
        selected=phase.decide(self.head,phase.center(i,self.camera_phase_s),self.shutter,None)
        assert abs(selected["cutoff_s"]-lock)<1e-8
        self.choices[i]=selected
        return selected["ms"],"fixed"


def main():
    rate=int(sys.argv.pop(1));directory=ROOT/str(rate);design=read(directory/"design.json")
    assert design["sample_hz"]==rate and rate in (200,500,1000)
    def collect_at_rate(args,rec):
        rough=importlib.import_module("isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg")
        original=rough.UnitreeGo2RoughEnvCfg_PLAY
        def rate_config():
            cfg=original()
            cfg.sim.dt=1/rate
            cfg.decimation=rate//50
            cfg.sim.render_interval=cfg.decimation
            cfg.scene.contact_forces.update_period=cfg.sim.dt
            cfg.scene.height_scanner.update_period=.02
            return cfg
        with patch.object(rough,"UnitreeGo2RoughEnvCfg_PLAY",rate_config):
            return ORIGINAL_COLLECT(args,rec)
    with patch.object(base.collect,"collect",collect_at_rate):
        if sys.argv[1]=="clock":
            with patch.object(base,"ROOT",directory),patch.object(base,"D",design),patch.object(base,"ClockRecorder",Dose):
                base.main()
        else:
            with patch.object(fixed,"ROOT",directory),patch.object(fixed,"d",design),patch.object(fixed,"FixedCamera",Camera),patch.object(base,"WindowRecorder",PreciseRecorder):
                fixed.main()

if __name__=="__main__":
    try:main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
