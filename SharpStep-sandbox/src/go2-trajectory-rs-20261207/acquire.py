"""New 1 kHz Go2 recordings; one deterministic PhysX scene per branch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "assets/go2-rough"
BRANCHES = ("keep", "stop", "reverse", "push")
N = 36
DT = .001
DEC = 20
STEPS = 350
SPLITS = np.random.default_rng(780141).permutation(["train"]*16 + ["val"]*8 + ["test"]*12).tolist()


def design():
    families = []
    for i in range(N):
        seed = 907001+i
        rng = np.random.default_rng(seed)
        onset = int(rng.integers(185, 225))*DEC
        yaw = rng.choice([-1, 1])*rng.uniform(.55, 1.65)
        forward = rng.uniform(.12, .72)
        lateral = rng.uniform(-.27, .27)
        families.append(dict(id=i, seed=seed, split=SPLITS[i], onset=int(onset),
                             yaw=float(yaw), forward=float(forward), lateral=float(lateral),
                             push_speed=float(rng.choice([-1, 1])*rng.uniform(.45,.85))))
    return families


def schedule(families, branch):
    values = np.zeros((STEPS+1,N,3), dtype="f4")
    for f in families:
        i=f["id"]; t=np.arange(STEPS+1)*DEC
        # Identical prescribed body commands in keep and externally perturbed push.
        xs=[0,900,1300,2200,2700,f["onset"]-40,f["onset"],f["onset"]+800,5800,6500,7000]
        values[:,i,0] = np.interp(t,xs,[0,0,f["forward"],f["forward"],f["forward"]*.65,f["forward"]*.65,f["forward"]*.65,f["forward"]*.65,.05,0,0])
        values[:,i,1] = np.interp(t,xs,[0,0,0,0,f["lateral"],f["lateral"],f["lateral"],f["lateral"],0,0,0])
        pre=f["yaw"]
        post={"keep":pre,"stop":0.,"reverse":-pre,"push":pre}[branch]
        values[:,i,2] = np.interp(t,[0,2150,2650,f["onset"]-20,f["onset"],f["onset"]+800,5800,7000],[0,0,pre,pre,post,post,0,0])
    return values


def run(branch):
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device="cpu")
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
    from isaaclab.sensors import ImuCfg
    from isaaclab.utils.math import quat_apply,quat_apply_inverse
    from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg_PLAY
    torch.set_num_threads(2)
    fs=design()
    dest=HERE/"native";dest.mkdir(exist_ok=True)
    specfile=HERE/"families.json"
    if specfile.exists():assert json.loads(specfile.read_text())==fs
    else: specfile.write_text(json.dumps(fs,indent=2))
    sched=torch.from_numpy(schedule(fs,branch))
    ids=torch.arange(N)
    class Velocity(UniformVelocityCommand):
        def _resample_command(self, ix):
            self.vel_command_b[ix]=sched[0,ix]
        def _update_command(self):
            self.vel_command_b.copy_(sched[self._env.episode_length_buf.clamp(max=STEPS),ids])
    cfg=UnitreeGo2RoughEnvCfg_PLAY()
    cfg.seed=780140; cfg.sim.device="cpu";cfg.sim.dt=DT
    cfg.decimation=DEC;cfg.sim.render_interval=DEC
    cfg.scene.num_envs=N; cfg.scene.env_spacing=3.0
    cfg.episode_length_s=10; cfg.curriculum=None
    cfg.scene.robot.spawn.usd_path=str(ASSETS/"go2.usd")
    cfg.scene.sky_light=None;cfg.scene.terrain.visual_material=None
    from isaaclab.terrains import MeshPlaneTerrainCfg, TerrainGeneratorCfg
    cfg.scene.terrain.terrain_type="generator"
    cfg.scene.terrain.terrain_generator=TerrainGeneratorCfg(size=(6.,6.),num_rows=1,num_cols=N,sub_terrains={"flat":MeshPlaneTerrainCfg(proportion=1.)},seed=780140)
    cfg.scene.contact_forces.update_period=DT
    cfg.scene.height_scanner.update_period=.020
    cfg.scene.sharpstep_imu=ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/base")
    cfg.events.reset_base.params["pose_range"]={}
    cfg.events.reset_base.params["velocity_range"]={}
    cfg.terminations.base_contact=None
    cmd=cfg.commands.base_velocity;cmd.class_type=Velocity
    cmd.heading_command=cmd.debug_vis=False;cmd.ranges.heading=None
    cmd.resampling_time_range=(10.,10.)
    env=ManagerBasedRLEnv(cfg=cfg)
    actor=torch.nn.Sequential(torch.nn.Linear(235,512),torch.nn.ELU(),torch.nn.Linear(512,256),torch.nn.ELU(),torch.nn.Linear(256,128),torch.nn.ELU(),torch.nn.Linear(128,12))
    w=torch.load(ASSETS/"policy.pt",map_location="cpu",weights_only=True)["actor_state_dict"]
    actor.load_state_dict({k.removeprefix("mlp."):v for k,v in w.items() if k.startswith("mlp.")});actor.eval()
    obs,_=env.reset(seed=780140)
    robot=env.scene["robot"]; imu=env.scene["sharpstep_imu"];contact=env.scene["contact_forces"]
    base=robot.body_names.index("base"); foot,names=contact.find_bodies(".*_foot")
    links=[robot.body_names.index(n) for n in names]
    at=env.action_manager.get_term(env.action_manager.active_terms[0])
    order=[at.IO_descriptor.joint_names.index(x) for x in robot.joint_names]
    off=torch.tensor([.15,0.,.15]).expand(N,-1).contiguous()
    samples=np.empty((STEPS*DEC,N,59),"f4")
    issued=np.empty((STEPS,N,27),"f4");clock=[]
    on=np.array([f["onset"] for f in fs]);log=[]
    # Physical IPC receipt for advance event packets with independently timestamped delivery.
    pin,pout=os.pipe()
    original=env.scene.update;tick=0
    def update(dt):
        nonlocal tick
        original(dt);tick+=1
        pose=robot.data.body_link_pose_w; q=pose[:,base,3:].contiguous()
        feet=quat_apply_inverse(q[:,None].expand(-1,4,-1).contiguous(),(pose[:,links,:3]-pose[:,base,None,:3]).contiguous())
        parts=[pose[:,base,:3]+quat_apply(q,off)-env.scene.env_origins,q,imu.data.ang_vel_b,imu.data.lin_acc_b,robot.data.joint_pos,robot.data.joint_vel,contact.data.net_forces_w[:,foot].norm(dim=-1),feet.reshape(N,12),pose[:,links,2]-env.scene.env_origins[:,2:3],robot.data.root_lin_vel_b[:,:2]]
        samples[tick-1]=torch.cat(parts,dim=1).numpy()
        clock.append((env.sim.current_time_step_index,float(imu._timestamp[0]),float(imu._timestamp_last_update[0])))
        for i in np.flatnonzero(on-60==tick):
            post=float(sched[on[i]//DEC,i,2])
            msg=json.dumps(dict(family=int(i),issued=tick,apply=int(on[i]),end=int(on[i]+800),yaw=post)).encode()
            assert len(msg)<4096 and os.write(pout,msg)==len(msg)
            read=os.read(pin,4096);assert read==msg
            log.append(dict(**json.loads(read),received=tick,sha256=hashlib.sha256(read).hexdigest()))
    env.scene.update=update
    process=env.action_manager.process_action
    def action(a):
        process(a)
        issued[tick//DEC]=torch.cat((env.command_manager.get_command("base_velocity"),at.processed_actions[:,order],a),1).numpy()
    env.action_manager.process_action=action
    with torch.inference_mode():
        for step in range(STEPS):
            np.testing.assert_array_equal(env.command_manager.get_command("base_velocity").numpy(),sched[step].numpy())
            if branch=="push":
                target=np.flatnonzero(on==tick)
                if len(target):
                    ix=torch.from_numpy(target)
                    vel=robot.data.root_vel_w[ix].clone();vel[:,1]+=torch.tensor([fs[i]["push_speed"] for i in target])
                    robot.write_root_velocity_to_sim(vel,env_ids=ix)
            obs,_,term,trunc,_=env.step(actor(obs["policy"]))
            assert not (term|trunc).any(),step
            if step%50==0:print("native step",branch,step,flush=True)
    assert tick==STEPS*DEC and len(log)==N
    os.close(pin);os.close(pout)
    clocks=np.array(clock);assert (np.diff(clocks[:,0])==1).all()
    assert np.allclose(np.diff(clocks[:,2]),DT,atol=.000001)
    assert np.isfinite(samples).all() and np.isfinite(issued).all()
    meta=dict(branch=branch,seed=780140,dt=DT,controller_dt=.02,foot_names=names,joint_names=robot.joint_names,
              offset=[.15,0,.15],physics="IsaacLab CPU PhysX",scene="plane",clock="post-physics-step; issue before first applied step",
              signals="position3 qWXYZ4 gyro3 properAccel3 q12 dq12 contact4 feetBody12 feetWorldZ4 rootVelocityBodyXY2",
              ports="bodyCmd3 processedTarget12 rawActor12; plan includes apply/end and yaw",
              pose_columns="foot height and root velocity reserved for diagnostics; never used as sensor inputs")
    with (dest/(branch+".partial")).open("wb") as stream:
        np.savez_compressed(stream,obs=samples,action=issued,clock=clocks,events=json.dumps(log),meta=json.dumps(meta))
    (dest/(branch+".partial")).replace(dest/(branch+".npz"))
    print("SAVED",branch,flush=True)

if __name__=="__main__":
    try: run(sys.argv[1])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
