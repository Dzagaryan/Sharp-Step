"""Настоящий кинематический PhysX-кубоид, его измеренное положение и оптическая сцена."""
import copy,json,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent
sys.path[:0]=[str(RUNS/'north-star-collider-scene-dev-v1'),str(RUNS.parent/'control_gs')]
import scene_v2,render
BASE=copy.deepcopy(scene_v2.SPEC)

def configure(d):
    spec=copy.deepcopy(BASE);p=np.asarray(d['anchor']);h=np.asarray(d['size'])/2
    spec['objects'][0]=dict(id=3,name='moving_target',min_m=list(p-h),max_m=list(p+h))
    scene_v2.SPEC=spec;scene_v2.install_renderer()

def make_scene(cfg,d):
    from isaaclab.assets import RigidObjectCfg
    import isaaclab.sim as sim
    scene_v2.add_colliders(cfg)
    cfg.scene.sharpstep_scene_moving_target=RigidObjectCfg(prim_path=scene_v2.prim_path('moving_target'),collision_group=-1,
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(d['anchor'])),
        spawn=sim.CuboidCfg(size=tuple(d['size']),rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True),
             mass_props=sim.MassPropertiesCfg(mass=1.0),collision_props=sim.CollisionPropertiesCfg(collision_enabled=True),
             visual_material=sim.PreviewSurfaceCfg(diffuse_color=tuple(n/255 for n in d['target_rgb']))))


def desired(d,route,t,static):
    p=np.array(d['anchor'],dtype=float)
    if static:return p
    v=route['offsets'];w=np.clip(t/d['knot_s'],0,len(v)-1)
    i=min(int(w),len(v)-2);u=w-i
    p[1]+=v[i]+(v[i+1]-v[i])*u**3*(10+u*(-15+6*u))
    return p


class World:
    def __init__(self,env,d,route,arm):
        from pxr import UsdGeom,UsdPhysics,UsdShade
        from omni.physx import get_physx_scene_query_interface
        import torch
        self.env=env;self.d=d;self.route=route;self.static=arm=='static';self.rows=[];self.rays=[]
        self.obj=env.scene['sharpstep_scene_moving_target'];self.view=self.obj.root_physx_view
        self.idx=torch.tensor([0],dtype=torch.int32,device='cpu')
        stage=env.scene.stage;root=stage.GetPrimAtPath(scene_v2.prim_path('moving_target'));mesh=stage.GetPrimAtPath(scene_v2.prim_path('moving_target')+'/geometry/mesh')
        material=UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
        shader=material.ComputeSurfaceSource()[0]
        color=shader.GetInput('diffuseColor').Get()
        self.color=tuple(round(float(n)*255) for n in color)
        assert self.color==tuple(d['target_rgb'])
        self.witness=dict(root=str(root.GetPath()),mesh=str(mesh.GetPath()),bound_material=str(material.GetPath()),shader_rgb=list(self.color),
             kinematic=bool(UsdPhysics.RigidBodyAPI(root).GetKinematicEnabledAttr().Get()),collision=bool(UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get()))
        assert self.witness['kinematic'] and self.witness['collision']
        self.query=get_physx_scene_query_interface()
    def read_and_advance(self,t):
        tf=self.view.get_transforms().clone();rv=self.view.get_velocities()[0].clone().cpu().numpy()
        xyz=tf[0,:3].clone().cpu().numpy()
        target=desired(self.d,self.route,t,self.static)
        self.rows.append((t,xyz,rv,tf[0,3:].clone().cpu().numpy(),target))
        if round(t*200)%20==0:
            x,y,z=map(float,xyz)
            hits=[]
            for origin,axis,dist in (((x-.5,y,z),(1.,0.,0.),.5-self.d['size'][0]/2),((x,y-.5,z),(0.,1.,0.),.5-self.d['size'][1]/2)):
                a=self.query.raycast_closest(origin,axis,.70)
                hits.append(dict(hit=bool(a['hit']),path=str(a.get('collision','')),distance=float(a['distance']) if a['hit'] else None,expected_m=dist))
            self.rays.append(dict(t=t,hits=hits))
        if t<self.d['duration_s']-1e-8:
            import torch
            tf[0,:3]=torch.tensor(desired(self.d,self.route,t+.005,self.static),dtype=tf.dtype)
            self.view.set_kinematic_targets(tf,self.idx)
    def positions(self,times):
        recent=self.rows[-20:];t=np.array([u[0] for u in recent]);p=np.stack([u[1] for u in recent])
        assert np.min(times)>=t[0]-1e-9 and np.max(times)<=t[-1]+1e-9
        return np.stack([np.interp(times,t,col) for col in p.T],axis=1)
    def finish(self,out):
        times,xyz,vel,q,cmd=map(np.asarray,zip(*self.rows,strict=True))
        np.savez(out/'physical-target.npz',time_s=times,measured_xyz=xyz,velocity_6d=vel,q_xyzw=q,commanded_xyz=cmd)
        (out/'target-witness.json').write_text(json.dumps(dict(usd=self.witness,rays=self.rays),separators=(',',':'))+'\n')


def geometry(d,view,xyz):
    half=np.array(d['size'])/2
    view.boxes[0]=np.r_[xyz-half,xyz+half]


def make_view(d,seed):
    configure(d)
    view=render.Renderer.from_pose(np.array(d['anchor']),np.eye(3),seed,True)
    view.atlas[2]=d['target_rgb']
    return view
