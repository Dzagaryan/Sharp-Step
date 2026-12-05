from pathlib import Path
from types import ModuleType,SimpleNamespace
from unittest.mock import patch
import importlib.util
import json
import os
import sys
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parents[1]
ROOT=RUNS.parent
s=importlib.util.spec_from_file_location("previous_command_transport",RUNS/"north-star-fast-turn-preview-physics-dev-v1/native.py")
original=importlib.util.module_from_spec(s);s.loader.exec_module(original)

class Recorder:
    def __init__(self,packet):
        self.bus=original.Wire(packet)
        self.writes=[]

    def telemetry(self,*unused):
        pass

    def sample(self,t,*unused):
        if not self.bus.events or t>self.bus.events[0]["sim_s"]+1e-9:
            self.bus.receive("observer",t)
        self.bus.publish(t)

    def steer_twist(self,t,default):
        self.bus.publish(t);self.bus.receive("motor",t)
        for v in self.bus.history["motor"]:
            packet=v["packet"]
            if packet["apply_sim_s"]-1e-9<=t<packet["end_sim_s"]-1e-9:
                return [packet[k] for k in ("forward_m_s","left_m_s","yaw_rad_s")]
        return default

    def issued(self,t,cmd,joint):
        self.latest=(t,np.array(cmd),np.array(joint))

    def applied(self,t,yaw,actor):
        at,cmd,joints=self.latest
        assert t==at and abs(cmd[2]-yaw)<1e-6
        self.writes.append((t,cmd,joints,np.array(actor)))

def run(key,dest):
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,device="cpu")
    import torch
    torch.set_num_threads(1)
    src=ROOT/"control_gs/motions_isaac.py"
    code=src.read_text()
    old="value[2] = float(vision.steer(max(0., relative_s), float(value[2])))"
    new="value.copy_(torch.as_tensor(vision.steer_twist(max(0., relative_s), value.tolist()),dtype=value.dtype))"
    assert code.count(old)==1
    mod=ModuleType("native_three_axis_velocity");mod.__file__=str(src)
    exec(compile(code.replace(old,new),str(src), "exec"),mod.__dict__)
    row=next(s for s in json.loads((HERE/"design.json").read_text())["clips"] if s["clip_id"]==key)
    rec=Recorder(row["packet"])
    mod.collect(SimpleNamespace(clip=key,output=dest/"physics",design=HERE/"design.json",assets=ROOT/"assets/go2-rough"),rec)
    assert len(rec.bus.events)==3
    original.save(dest/"wire.json",dict(events=rec.bus.events))
    t,cmd,joints,act=map(np.stack,zip(*rec.writes))
    np.savez(dest/"actor.npz",t=t,cmd=cmd,joints=joints,actions=act)

if __name__=="__main__":
    try:
        run(sys.argv[1],Path(sys.argv[2]))
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
