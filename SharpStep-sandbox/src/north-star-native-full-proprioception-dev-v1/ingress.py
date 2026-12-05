"""Native sensor and command ports. Source availability and 5-sample histories are logged."""
from collections import deque
import importlib.util
from pathlib import Path

import numpy as np
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("frozen_ingress",H.parent/"north-star-native-modality-control-dev-v1/ingress.py")
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
class JointCommands:
    def __init__(self):
        self.recent=deque(maxlen=6);self.count=0
    def push(self,t,issued_host,body,joint):
        self.recent.append((t,issued_host,joint.astype(float).copy()));self.count+=1
    def read(self,t,host):
        eligible=[entry for entry in self.recent if entry[0]<t-1.e-8 and entry[1]<=host][-5:]
        if len(eligible)<5:return None,None
        values=np.stack([e[2] for e in eligible])
        return np.r_[values[-1],values.mean(0)],dict(sim=[e[0] for e in eligible],host=eligible[-1][1])
class FullSensors(old.SensorPort):
    def read(self,t,host):
        rows=[[e for e in port if e[1]<=t+1e-10 and e[2]<=host] for port in self.ports]
        if t<.1-1e-9 or not all(rows) or len(rows[1])<5:return None,None
        selected=[p[-1] for p in rows];joints=rows[1][-5:];v=np.stack([r[3] for r in joints])
        result=np.r_[selected[0][3],v[-1],v.mean(0),selected[2][3]/100]
        witness=dict(measured=[e[0] for e in selected],release=[e[1] for e in selected],host=[e[2] for e in selected],
                     joint_measured=[e[0] for e in joints],joint_release=[e[1] for e in joints],joint_host=[e[2] for e in joints])
        return result,witness
class Ingress(old.Ingress):
    def __init__(self,arm):
        assert arm in ("RQ","RS","RSfull","RSfullQ")
        self.sensors=None if arm=="RQ" else old.SensorPort() if arm=="RS" else FullSensors()
        self.commands=JointCommands() if arm in ("RQ","RSfullQ") else None
        self.rgb=deque(maxlen=3);self.log={}
