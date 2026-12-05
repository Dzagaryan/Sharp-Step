"""Парный RGB-серворегулятор с причинным прогнозом потери цели."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np

from policy import History,marker,probability
ROOT=Path(__file__).resolve().parent;WIDE=ROOT.parent/'north-star-moving-target-wide-dev-v1'
sp=importlib.util.spec_from_file_location('calibrated_fixed_optics',WIDE/'native.py')
wide=importlib.util.module_from_spec(sp);sp.loader.exec_module(wide)
engine=wide.base;engine.ROOT=ROOT


class PredictiveCamera(engine.Camera):
    def __init__(self,d,route,arm,out):
        super().__init__(d,route,arm,out)
        self.history=History(commands=arm=='C')
        self.model=None
        if arm in ('S','C'):
            with np.load(ROOT/('weights-'+arm+'.npz')) as z:self.model={k:z[k] for k in z}
        self.last_start=-1000;self.events=[]
        original=self.telemetry
        def measured(t,g,a,q,dq,forces):
            original(t,g,a,q,dq,forces)
            self.history.telemetry(t,g,a,q,dq,forces)
        self.telemetry=measured
    def issued(self,t,cmd,target):
        super().issued(t,cmd,target)
        self.history.issued(t,cmd,target)
    def steer(self,t,default):
        ordinary=super().steer(t,default)
        k=round(t*50);entry=self.pending[k];i=entry['selected']
        risk=None;vector=None;trigger=False;o=None
        if i is not None and self.arm!='base':
            o=marker(self.enh[i])
            assert (None if o is None else o[0])==entry['u']
            group=self.history.features(k/50,o)
            if group is not None:
                vector=group[0 if self.arm=='S' else 1]
                risk=probability(self.model,vector)
                if risk>=.5 and k>=self.last_start+30:
                    trigger=True;self.last_start=k
        active=k<self.last_start+15
        value=.25*ordinary-.75*.7 if active else ordinary
        entry.update(observed_yaw=ordinary,anticipatory=active,yaw=value)
        self.events.append(dict(tick=k,frame=i,marker=o,risk=risk,trigger=trigger,active=active,features=None if vector is None else vector.tolist()))
        return value
    def finish(self):
        super().finish()
        (self.out/'policy-logs.json').write_text(json.dumps(self.events,separators=(',',':'))+'\n')

engine.Camera=PredictiveCamera
if __name__=='__main__':
    try:engine.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
