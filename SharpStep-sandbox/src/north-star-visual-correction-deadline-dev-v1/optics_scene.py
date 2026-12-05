"""Три статические метки; считывание материала из фактической сцены USD."""
import json,sys
from bisect import bisect_right
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
sys.path[:0]=[str(RUNS/'north-star-collider-scene-dev-v1'),str(RUNS.parent/'control_gs')]
import scene_v2
import render
from visual_servo import ServoVision

D=json.loads((ROOT/'design.json').read_text())
COLORS=[tuple(D[k]) for k in ('neutral_rgb','active_rgb')]
def install():
    scene_v2.SPEC=dict(scene_v2.SPEC,objects=D['objects'])
    scene_v2.install_renderer()
def atlas(seed,colors):
    tex=scene_v2.textures(seed)
    for j,color in enumerate(colors):tex[j+2,:,:]=color
    return tex


class World:
    def __init__(self,env,probe,sign,count):
        from pxr import UsdShade,Sdf,Gf,UsdGeom
        from omni.physx import get_physx_scene_query_interface
        self.env=env;self.probe=probe;self.given=sign;self.count=count;self.history=[]
        self.inputs=[];self.names=[];self.colors=None;self.attributes=[]
        self.bounds=[];self.shaders=[];stage=env.scene.stage
        cache=UsdGeom.BBoxCache(0,['default','render','proxy'])
        query=get_physx_scene_query_interface()
        for b in D['objects']:
            name=b['name'];mesh=stage.GetPrimAtPath(scene_v2.prim_path(name)+'/geometry/mesh')
            material=UsdShade.Material.Define(stage,'/World/SharpStepCueLooks/'+name)
            shader=UsdShade.Shader.Define(stage,material.GetPath().AppendChild('shader'));shader.CreateIdAttr('UsdPreviewSurface')
            inp=shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
            UsdShade.MaterialBindingAPI.Apply(mesh).Bind(material)
            self.inputs.append(inp);self.names.append(name);self.shaders.append(shader)
            self.attributes.append(UsdGeom.Gprim(mesh).CreateDisplayColorAttr())
            box=cache.ComputeWorldBound(mesh).ComputeAlignedRange()
            y=.5*(b['min_m'][1]+b['max_m'][1]);z=.5*(b['min_m'][2]+b['max_m'][2])
            hit=query.raycast_closest((2.75,y,z),(1.,0.,0.),.5)
            assert hit['hit'] and scene_v2.prim_path(name) in str(hit['collision'])
            self.bounds.append(dict(name=name,mesh=str(mesh.GetPath()),min_m=list(box.GetMin()),max_m=list(box.GetMax()),
                 material=str(material.GetPath()),binding=str(UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0].GetPath()),
                 ray_path=str(hit['collision']),ray_depth_m=float(hit['distance'])))
    def update(self,t):
        from pxr import Gf
        begin=self.probe/30.;end=(self.probe+self.count)/30.
        sign=self.given if begin-1e-12<=t<end-1e-12 else 'Z'
        current=tuple(COLORS[int(sign=='L' and j==0 or sign=='R' and j==2)] for j in range(3))
        if current==self.colors:return
        readback=[]
        for inp,attr,value in zip(self.inputs,self.attributes,current,strict=True):
            vx=Gf.Vec3f(*[v/255. for v in value]);inp.Set(vx);attr.Set([vx])
            rc=tuple(round(float(v)*255) for v in inp.Get())
            assert rc==value
            readback.append(rc)
        self.colors=tuple(readback);self.history.append((t,self.colors))

    def at(self,t):
        i=bisect_right([e[0] for e in self.history],t+1e-10)-1
        assert i>=0
        return self.history[i][1]


def read_markers(image):
    r,g,b=cv2.split(image)
    cyan=(g>=90)&(cv2.subtract(g,r)>=45)&(cv2.subtract(b,r)>=45)
    orange=(r>=90)&(cv2.subtract(r,g)>=36)&(cv2.subtract(g,b)>=25)
    def components(mask):
        mask=cv2.morphologyEx(mask.astype('u1'),cv2.MORPH_CLOSE,np.ones((5,5),'u1'))
        n,_,stats,cs=cv2.connectedComponentsWithStats(mask,connectivity=8)
        return [(float(cs[i,0]),int(stats[i,4])) for i in range(1,n) if stats[i,4]>=80]
    neutral=components(cyan); lit=components(orange)
    confirmed=ServoVision.find_box(image)
    if lit:assert confirmed==max(lit,key=lambda v:v[1])[0]
    points=sorted([u for u,_ in neutral+lit])
    return points,confirmed


class Controller:
    def __init__(self):
        self.index=1;self.last_u=None;self.yaw=0.
    def observe(self,image):
        points,orange=read_markers(image)
        rank=None
        if len(points)==3 and orange is not None:
            rank=points.index(orange);self.index=rank
        if len(points)==3:u=points[self.index]
        elif orange is not None:u=orange
        elif points and self.last_u is not None:u=min(points,key=lambda x:abs(self.last_u-x))
        else:u=None
        if u is not None:
            self.last_u=u;self.yaw=float(np.clip(-2.4*(u-250.)/276.,-.7,.7))
        return dict(points=points,orange=orange,rank=rank,current_rank=self.index,used_u=u,yaw=self.yaw)
