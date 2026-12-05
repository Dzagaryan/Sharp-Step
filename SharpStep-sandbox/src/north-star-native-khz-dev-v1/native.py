"""Наблюдение каждой реальной миллисекунды физики и заблаговременная доставка yaw."""
import importlib,importlib.util,json,os,sys,traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parent; RUNS=ROOT.parent;STAND=RUNS.parent
spec=importlib.util.spec_from_file_location('dense_native_chain',RUNS/'north-star-dense-commands-dev-v1/native.py')
dense=importlib.util.module_from_spec(spec);spec.loader.exec_module(dense)
D=json.loads((ROOT/'design.json').read_text())
dense.D=D


class Recorder(dense.Recorder):
    def __init__(self,bus,out):
        super().__init__(bus,out)
        self.clock=[]

    def telemetry(self,*args):pass

    def sample(self,t,pos,quat,gyro):
        if self.observer_pending:
            self.bus.receive('observer',t,self.observer)
            self.observer_pending=False
        self.bus.publish(t)
        if any(abs(i/50.-t)<1e-9 for i in self.bus.sent):self.observer_pending=True
        imu=self.env.scene['sharpstep_imu']
        self.clock.append((t,imu._timestamp[0].item(),imu._timestamp_last_update[0].item(),self.env.sim.current_time_step_index,imu._dt))
        if round(t*1000) in (0,1400,2800):
            self.witness.append(dense.scene_v2.capture_physx_witness(self.env,t,pos,quat))

    def finish(self,route,branch):
        t,host,issue,command,joints,actor=map(np.asarray,zip(*self.actors,strict=True))
        np.savez(self.out/'actual-actions.npz',applied_s=t,applied_host_monotonic_s=host,issued_host_monotonic_s=issue,
                 command_body_3=command,raw_actor_12=actor,processed_joint_targets_12=joints)
        tb,p,q,v=map(np.asarray,zip(*self.body,strict=True))
        np.savez(self.out/'body-truth.npz',time_s=tb,root_pos_w=p,root_quat_wxyz=q,lin_vel_w=v)
        t,ts,last,steps,dt=map(np.asarray,zip(*self.clock,strict=True))
        np.savez(self.out/'native-clock.npz',relative_s=t,sensor_clock_s=ts,last_measurement_s=last,physics_step=steps,imu_native_dt_s=dt)
        dense.save(self.out/'bus.json',dict(events=self.bus.events,transport='two native kernel pipes'))
        dense.save(self.out/'colliders.json',dict(snapshots=self.witness))
        self.bus.close()


def main(route,branch):
    assert [route,branch] in D['assignments']
    cfgroute=next(r for r in D['clips'] if r['clip_id']==route)
    out=ROOT/'cases'/f'{route}-{branch}'
    assert not (out/'actual-actions.npz').exists()
    bus=dense.Source(cfgroute['signs'][branch]);rec=Recorder(bus,out)
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,device='cpu')
    import torch
    torch.set_num_threads(1)
    rough_env_cfg=importlib.import_module('isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg')
    config_class=rough_env_cfg.UnitreeGo2RoughEnvCfg_PLAY
    def Native():
        cfg=config_class()
        cfg.sim.dt=.001
        cfg.decimation=round(.020/cfg.sim.dt)
        cfg.sim.render_interval=cfg.decimation
        cfg.scene.contact_forces.update_period=cfg.sim.dt
        cfg.scene.height_scanner.update_period=cfg.sim.dt*cfg.decimation
        assert cfg.sim.dt==.001 and cfg.decimation==20
        return cfg
    envs=importlib.import_module('isaaclab.envs');factory=envs.ManagerBasedRLEnv
    def create(cfg):
        dense.scene_v2.add_colliders(cfg)
        rec.env=factory(cfg)
        assert abs(rec.env.sim.get_physics_dt()-.001)<1e-9 and cfg.decimation==20
        return rec.env
    with patch.object(rough_env_cfg,'UnitreeGo2RoughEnvCfg_PLAY',Native),patch.object(envs,'ManagerBasedRLEnv',create):
        dense.collect.collect(SimpleNamespace(clip=route,output=out/'physics',design=ROOT/'design.json',assets=STAND/'assets/go2-rough'),rec)
    rec.finish(route,branch)
    assert len(bus.events)==12 and len(rec.clock)==2801 and len(rec.actors)==140
    meta=out/'physics/metadata.json'
    original=json.loads(meta.read_text())
    original['provenance']['subsequent_image_render']='Separate offline 24-subpose optical test. Motor trajectory open-loop with respect to vision.'
    dense.save(meta,original)

if __name__=='__main__':
    try:main(sys.argv[1],sys.argv[2])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
