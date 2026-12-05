"""Реальные callbacks каждого измерения, принятия моторной команды и нативного 12D действия."""
import importlib,json,os,sys,time,traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parent;STAND=ROOT.parents[1];sys.path.insert(0,str(STAND/'control_gs'))
class Recorder:
    def __init__(self):self.clocks=[];self.acts=[];self.tele_count=0
    def telemetry(self,t,*values):self.tele_count+=1
    def sample(self,t,pos,quat,gyro):
        imu=self.env.scene['sharpstep_imu'];self.clocks.append((t,self.env.sim.current_time_step_index,imu._timestamp[0].item(),imu._timestamp_last_update[0].item(),time.monotonic()))
    def steer(self,t,cmd):return cmd
    def issued(self,t,cmd,joint):self.current=(t,cmd,joint,time.monotonic())
    def applied(self,t,yaw,raw):
        ts,cmd,joint,host=self.current;assert t==ts and np.isclose(cmd[2],yaw);self.acts.append((t,cmd,joint,raw,host,time.monotonic()))
    def finish(self,out):
        assert len(self.clocks)==self.tele_count==1001 and len(self.acts)==250
        t,steps,ts,ls,host=map(np.asarray,zip(*self.clocks,strict=True));t2,cmd,js,raw,issued,applied=map(np.asarray,zip(*self.acts,strict=True))
        np.savez(out/'native-events.npz',sim_s=t,step_index=steps,imu_clock_s=ts,imu_last_updated_s=ls,observed_host_s=host,
          motor_s=t2,body_request=cmd,raw_actor=raw,joint_applied=js,motor_issued_host_s=issued,motor_applied_host_s=applied)
def main(key):
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    import torch
    torch.set_num_threads(1)
    import motions_isaac
    envs=importlib.import_module('isaaclab.envs');factory=envs.ManagerBasedRLEnv;rec=Recorder();out=ROOT/'physical'/key
    def setup(cfg):rec.env=factory(cfg);return rec.env
    with patch.object(envs,'ManagerBasedRLEnv',setup):
        motions_isaac.collect(SimpleNamespace(clip=key,output=out/'physics',design=ROOT/'design.json',assets=STAND/'assets/go2-rough'),rec)
    rec.finish(out)
if __name__=='__main__':
    try:main(sys.argv[1])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
