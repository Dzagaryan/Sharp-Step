"""Native PhysX at 4 kHz. The published packet and 50 Hz motor run on their original clock."""
import importlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
SOURCE=RUNS/"north-star-fast-turn-preview-physics-dev-v1"
spec=importlib.util.spec_from_file_location("recorded_wire",SOURCE/"native.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


class Recorder:
    def __init__(self, packet):
        self.bus=old.Wire(packet)
        self.ticks=[]
        self.control=[]

    def steer(self,t,nominal):
        self.bus.publish(t)
        self.bus.receive("motor",t)
        for event in self.bus.history["motor"]:
            p=event["packet"]
            if p["apply_sim_s"]-1e-10<=t<p["end_sim_s"]-1e-10:
                return p["yaw_rad_s"]
        return nominal

    def sample(self,t,position,quat,gyro):
        self.bus.publish(t)
        if t>=self.bus.payload["issued_sim_s"]+.005-1e-10:
            self.bus.receive("observer",t)
        imu=self.env.scene["sharpstep_imu"]
        self.ticks.append((t,self.env.sim.current_time_step_index,imu._timestamp_last_update[0].item()))

    def issued(self,t,cmd,joint):
        self.current=(t,cmd,joint)

    def applied(self,t,yaw,raw):
        stamp,cmd,joint=self.current
        assert stamp==t and abs(yaw-cmd[2])<1e-6
        self.control.append((t,cmd,joint,raw))

    def finish(self,out):
        events=self.bus.events
        assert len(events)==3 and len(self.ticks)==6721 and len(self.control)==84
        (out/"wire.json").write_text(json.dumps(events,indent=2)+"\n")
        t,k,imu=map(np.asarray,zip(*self.ticks,strict=True))
        u,cmd,joint,raw=map(np.asarray,zip(*self.control,strict=True))
        np.savez_compressed(out/"native.npz",t=t,step=k,imu_s=imu,motor_s=u,cmd=cmd,joint=joint,actor=raw)
        for pair in self.bus.fds.values():
            for fd in pair:
                os.close(fd)


def run(key,out):
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,device="cpu")
    import torch
    import motions_isaac
    torch.set_num_threads(1)
    module=importlib.import_module("isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg")
    envs=importlib.import_module("isaaclab.envs")
    cfgbase=module.UnitreeGo2RoughEnvCfg_PLAY
    envbase=envs.ManagerBasedRLEnv
    def config():
        cfg=cfgbase()
        cfg.sim.dt=.00025
        cfg.decimation=80
        cfg.sim.render_interval=80
        cfg.scene.contact_forces.update_period=cfg.sim.dt
        cfg.scene.height_scanner.update_period=.020
        return cfg
    choice=next(s for s in json.loads((HERE/"design.json").read_text())["clips"] if s["clip_id"]==key)
    recorder=Recorder(choice["packet"])
    def create(cfg):
        recorder.env=envbase(cfg)
        assert np.isclose(recorder.env.sim.get_physics_dt(), .00025,rtol=0,atol=1e-10) and cfg.decimation==80
        return recorder.env
    with patch.object(module,"UnitreeGo2RoughEnvCfg_PLAY",config),patch.object(envs,"ManagerBasedRLEnv",create):
        motions_isaac.collect(SimpleNamespace(clip=key,output=out/"physics",design=HERE/"design.json",assets=RUNS.parent/"assets/go2-rough"),recorder)
    recorder.finish(out)


if __name__=="__main__":
    try:
        run(sys.argv[1],Path(sys.argv[2]))
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
