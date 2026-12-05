"""Физические события Go2 и независимые каналы реальной выдачи/приёма команды."""
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
STAND = RUNS.parent
sys.path[:0] = [str(STAND/"control_gs"),str(RUNS/"north-star-window-policy-v1")]
from servo_motion import ServoMotion
from window_schedule import decide

def load_old():
    spec = importlib.util.spec_from_file_location("previous_physical_recorder",RUNS/"north-star-fresh-gs20-motion-dev-v1/native.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def save(path, data):
    path.write_text(json.dumps(data,indent=1,allow_nan=False)+"\n")

class Wire:
    def __init__(self, payload):
        self.payload = payload
        self.fds = {k:os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK) for k in ("motor","observer")}
        self.history = {"motor":[],"observer":[]}
        self.events = []

    def log(self, kind, t, wire):
        packet = json.loads(wire)
        self.events.append(dict(kind=kind,sim_s=float(t),host_s=time.monotonic(),hex=wire.hex(),sha256=hashlib.sha256(wire).hexdigest(),packet=packet))
        return packet

    def publish(self,t):
        if self.events or abs(t-self.payload["issued_sim_s"])>1e-9:
            return
        wire = json.dumps(self.payload,sort_keys=True,separators=(",",":")).encode("ascii")
        for _,fd in self.fds.values():
            assert os.write(fd,wire)==len(wire)
        self.log("issued",t,wire)

    def receive(self,channel,t):
        try:
            wire = os.read(self.fds[channel][0],2048)
        except BlockingIOError:
            return
        self.history[channel].append(dict(sim_s=float(t),packet=self.log(channel,t,wire)))

class Recorder(load_old().Recorder):
    def __init__(self,payload):
        super().__init__()
        self.bus = Wire(payload)
        self.sensor = ServoMotion()
        self.frames = []

    def steer(self,t,default):
        self.bus.publish(t)
        self.bus.receive("motor",t)
        for receipt in self.bus.history["motor"]:
            packet = receipt["packet"]
            if packet["apply_sim_s"]-1e-9 <= t < packet["end_sim_s"]-1e-9:
                return packet["yaw_rad_s"]
        return default

    def telemetry(self,t,*args):
        super().telemetry(t,*args)
        self.sensor.telemetry(t,*args)

    def sample(self,t,pos,quat,gyro):
        super().sample(t,pos,quat,gyro)
        if not self.bus.events or t > self.bus.events[0]["sim_s"]+1e-9:
            self.bus.receive("observer",t)
        self.bus.publish(t)
        while len(self.frames)<150:
            frame = len(self.frames)
            c = (frame+.5)/30
            lock = float(np.floor((c-.020)*200+1e-8)/200)
            if t < lock-1e-9:
                break
            receipt = next((v for v in self.bus.history["observer"] if v["sim_s"]<=lock+1e-9),None)
            s = decide(self.sensor,c,"S")
            p = decide(self.sensor,c,"C_active",receipt)
            self.frames.append(dict(frame_id=frame,center_s=c,lock_s=lock,evaluated_s=t,ms_S=s["ms"],ms_P=p["ms"],sensor_ready=s["sensor_ready"],score_px=s["score_px"],receipt_sim_s=receipt["sim_s"] if receipt else None,plan_active=p["plan_active"],plan_override=p["plan_override"]))
    def finish(self,out):
        super().finish(out)
        assert len(self.bus.events)==3 and len(self.frames)==150
        save(out/"wire.json",{"events":self.bus.events})
        save(out/"frames.json",{"frames":self.frames})
        for pair in self.bus.fds.values():
            for fd in pair:
                os.close(fd)

def run(key,root):
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True,device="cpu")
    import torch
    import isaaclab.envs as envs
    import motions_isaac
    torch.set_num_threads(1)
    spec = next(c for c in json.loads((ROOT/"design.json").read_text())["clips"] if c["clip_id"]==key)
    rec = Recorder(spec["packet"])
    original = envs.ManagerBasedRLEnv
    def factory(cfg):
        rec.env = original(cfg)
        return rec.env
    with patch.object(envs,"ManagerBasedRLEnv",factory):
        motions_isaac.collect(SimpleNamespace(clip=key,output=root/"physics",design=ROOT/"design.json",assets=STAND/"assets/go2-rough"),rec)
    rec.finish(root)
if __name__=="__main__":
    try:
        run(sys.argv[1],Path(sys.argv[2]))
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
