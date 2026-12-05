"""Shared world geometry for the fixed, physically collidable development scene."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
STAND = HERE.parents[1]
sys.path.insert(0, str(STAND / "control_gs"))
import render

DESIGN = json.loads((HERE / "design.json").read_text())
SPEC = DESIGN["scene"]


def optical_scene(seed):
    lo, hi = SPEC["bounds_min_m"], SPEC["bounds_max_m"]
    return {
        "seed":int(seed), "world_origin_m":[0.,0.,0.], "scene_to_world_R":np.eye(3).tolist(),
        "coordinate_frame":"Fixed world FLU/XYZ. World origin and axes independent of the camera.",
        "floor_z_m":lo[2], "wall_x_m":hi[0], "bounds_min_m":lo, "bounds_max_m":hi,
        "objects":SPEC["objects"], "object_ids":{"1":"flat_terrain","2":"far_wall","3":"heading_target","4":"left_near_rail","5":"right_near_rail","6":"room_surround"},
        "illumination":"Original time-invariant face shading; Poisson/read noise added by the original Photon pipeline.",
        "floor_model":"Plane coincident with native PhysX flat terrain, verified by world raycasts.",
    }


def textures(seed):
    atlas = render.texture_atlas(seed).copy()
    for surface in (0,1,3,4,5):
        gray = cv2.cvtColor(atlas[surface], cv2.COLOR_RGB2GRAY)
        if surface in (3,4):
            y,x=np.indices(gray.shape)
            pattern = 28 + 154*((x//11+y//23)%2) + 22*((x//37+y//13)%2)
            gray = cv2.addWeighted(gray,.26,pattern.astype("u1"),.74,0.)
        atlas[surface] = gray[:,:,None]
    return np.ascontiguousarray(atlas)


def fixed_scene(self, _first_pos, _first_rotation, seed, _varied):
    self.scene = optical_scene(seed)
    self.basis = np.eye(3)
    self.origin = np.zeros(3)
    self.bounds = np.asarray(self.scene["bounds_min_m"]+self.scene["bounds_max_m"],dtype="f8")
    self.boxes = np.asarray([b["min_m"]+b["max_m"] for b in self.scene["objects"]],dtype="f8")
    self.lens = np.asarray([render.FX,render.FX,render.CX,render.CY],dtype="f8")
    self.atlas = textures(seed)
    self.call = render.load_kernel()
    self.linear = np.empty((render.H,render.W,3),dtype="f4")
    self.depth = np.empty((render.H,render.W),dtype="f4")
    self.ids = np.empty((render.H,render.W),dtype="u1")


def install_renderer():
    render.Renderer._set_scene = fixed_scene


def solids():
    walls = []
    lo,hi = (np.asarray(SPEC[k]) for k in ("bounds_min_m","bounds_max_m"))
    thickness = SPEC["wall_thickness_m"]
    for axis, sign, name in ((0,-1,"back_wall"),(0,1,"far_wall"),(1,-1,"right_wall"),(1,1,"left_wall"),(2,1,"ceiling")):
        low, high = lo.copy(), hi.copy()
        if sign>0:
            low[axis] = hi[axis]
            high[axis] = hi[axis]+thickness
        else:
            high[axis] = lo[axis]
            low[axis] = lo[axis]-thickness
        walls.append({"name":name,"min_m":low.tolist(),"max_m":high.tolist()})
    return SPEC["objects"] + walls


def prim_path(name):
    return "/World/SharpStepSceneV2/" + name


def add_colliders(cfg):
    from isaaclab.assets import AssetBaseCfg
    import isaaclab.sim as sim

    cfg.sim.enable_scene_query_support = True
    for solid in solids():
        name=solid["name"]
        lower,upper = np.asarray(solid["min_m"]),np.asarray(solid["max_m"])
        center = tuple((lower+upper)/2.)
        config = AssetBaseCfg(
            prim_path=prim_path(name), collision_group=-1,
            init_state=AssetBaseCfg.InitialStateCfg(pos=center),
            spawn=sim.CuboidCfg(size=tuple(upper-lower),collision_props=sim.CollisionPropertiesCfg(collision_enabled=True)),
        )
        setattr(cfg.scene, "sharpstep_scene_"+name, config)


def capture_physx_witness(env, t, camera_position, quaternion_wxyz):
    from omni.physx import get_physx_scene_query_interface
    from pxr import Usd,UsdGeom,UsdPhysics

    stage=env.scene.stage
    usd=[]
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
    for solid in solids():
        name=solid["name"]
        mesh=stage.GetPrimAtPath(prim_path(name)+"/geometry/mesh")
        bounds=cache.ComputeWorldBound(mesh).ComputeAlignedRange()
        usd.append({"name":name,"path":str(mesh.GetPath()),
                    "usd_min_m":list(bounds.GetMin()),"usd_max_m":list(bounds.GetMax()),
                    "collision_enabled":mesh.HasAPI(UsdPhysics.CollisionAPI) and bool(UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get()),
                    "rigid_body_enabled":bool(mesh.HasAPI(UsdPhysics.RigidBodyAPI))})
    rays=[]
    query=get_physx_scene_query_interface()
    probes=[
        ("heading_target",[2.75,-.40,.72],[1,0,0],.25),
        ("left_near_rail",[2.1,.20,.22],[0,1,0],.26),
        ("right_near_rail",[2.1,-.20,.22],[0,-1,0],.26),
        ("back_wall",[-3.70,1.1,.92],[-1,0,0],.30),
        ("far_wall",[4.70,1.1,.92],[1,0,0],.30),
        ("left_wall",[2.2,1.7,1.1],[0,1,0],.30),
        ("right_wall",[2.2,-1.7,1.1],[0,-1,0],.30),
        ("ceiling",[2.3,1.1,1.70],[0,0,1],.30),
    ]
    probes.extend(("flat_terrain",[x,y,.30],[0,0,-1],.30) for x,y in ((-.6,.2),(.9,.12),(1.90,-.20),(2.55,.12)))
    for name,origin,direction,expected in probes:
        hit=query.raycast_closest(tuple(origin),tuple(direction),.72)
        rays.append({"name":name,"origin_m":origin,"direction":direction,"hit":bool(hit["hit"]),
                     "hit_path":str(hit.get("collision",hit.get("rigidBody",""))),
                     "rigidBody":str(hit.get("rigidBody","")),
                     "distance_m":float(hit["distance"]) if hit["hit"] else None,
                     "position_m":list(hit["position"]) if hit["hit"] else None,"expected_distance_m":expected})
    from scipy.spatial.transform import Rotation
    attitude=Rotation.from_quat(np.asarray(quaternion_wxyz)[[1,2,3,0]])
    image_rays=[]
    for u,v in ((191,107),(32,128),(352,128),(125,170),(270,64)):
        optical_ray=np.asarray([1.,(render.CX-u)/render.FX,(render.CY-v)/render.FX])
        world_ray=attitude.apply(optical_ray/np.linalg.norm(optical_ray))
        origin=np.asarray(camera_position,dtype="f8")
        hit=query.raycast_closest(tuple(origin),tuple(world_ray),12.)
        image_rays.append({"pixel_uv":[u,v],"origin_m":origin.tolist(),"direction":world_ray.tolist(),
                "hit":bool(hit["hit"]),"hit_path":str(hit.get("collision",hit.get("rigidBody",""))),
                "distance_m":float(hit["distance"]) if hit["hit"] else None,
                "position_m":list(hit["position"]) if hit["hit"] else None})
    return {"native_s":float(t),"camera_position_m":np.asarray(camera_position).tolist(),
            "camera_orientation_wxyz":np.asarray(quaternion_wxyz).tolist(),
            "usd":usd,"rays":rays,"image_rays":image_rays,"frame":"world XYZ in metres",
            "physics_prim_paths":{obj["name"]:prim_path(obj["name"]) for obj in solids()}}
