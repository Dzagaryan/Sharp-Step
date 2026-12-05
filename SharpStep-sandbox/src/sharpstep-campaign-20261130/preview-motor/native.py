"""Native motor callback with an exactly one-tick additional yaw pulse and genuine existing packet bus."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
H=Path(__file__).resolve().parent
ROOT=H.parents[2];RUNS=ROOT/'runs';OLD=RUNS/'north-star-fast-turn-preview-physics-dev-v1'
spec=importlib.util.spec_from_file_location('old_fork_native',OLD/'native.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
def run(path,design,key,mode):
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    import torch
    import isaaclab.envs as envs
    import motions_isaac
    from unittest.mock import patch
    from types import SimpleNamespace
    import numpy as np
    torch.set_num_threads(1)
    s=next(v for v in json.loads(design.read_text())['clips'] if v['clip_id']==key)
    class Recorder(base.Recorder):
        def __init__(self):
            super().__init__(s['packet']);self.decision=None;self.source=[];self.tele=[];self.decision_meta={}
        def steer(self,t,default):
            value=super().steer(t,default)
            if abs(t-(s['packet']['apply_sim_s']-.02))<.00001:
                if self.decision is not None:raise ValueError('Repeated preturn decision')
                if mode in ('minus','zero','plus'):
                    delta={'minus':-.3,'zero':0.,'plus':.3}[mode];self.decision_meta=dict(arm=mode)
                else:
                    from controller import decide
                    delta,self.decision_meta=decide(mode,t,s,value,self.bus.history['observer'],self.source,self.tele,path,design)
                self.decision=dict(t=t,base=float(value),delta=float(delta),**self.decision_meta)
                return value+delta
            return value
        def telemetry(self,t,*args):
            self.tele.append((t,*args));super().telemetry(t,*args)
        def sample(self,t,pos,quat,gyro):
            self.source.append((t,pos,quat));super().sample(t,pos,quat,gyro)
    rec=Recorder()
    original=envs.ManagerBasedRLEnv
    def factory(cfg):
        rec.env=original(cfg);return rec.env
    with patch.object(envs,'ManagerBasedRLEnv',factory):
        motions_isaac.collect(SimpleNamespace(clip=key,output=path/'physics',design=design,assets=ROOT/'assets/go2-rough'),rec)
    rec.finish(path);assert rec.decision is not None
    (path/'decision.json').write_text(json.dumps(rec.decision,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    try:run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
