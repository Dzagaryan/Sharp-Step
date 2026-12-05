"""Resolve optical mask absence and check apparent false positives during the actual exposure."""
from collections import Counter
import os
import sys
from pathlib import Path
import diagnose
os.sched_setaffinity(0,{25})
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
sys.path.insert(0,str(diagnose.ROOT.parent/"north-star-wall-clock-v1"))
from gather_launcher import load
from render import Renderer
from diagnose import SRC,ROOT,N,read,save,classify_box


def inspect(clip,arm):
    folder=SRC/"cases"/f"{clip}-{arm}";v=folder/"vision"
    if (folder/"failed-exit-code.txt").exists():
        return dict(failed=True,clip=clip,arm=arm)
    log=read(v/"controller.json")
    scene=log["scene"];seed=log["seed"]
    with np.load(v/"frames.npz") as z:
        origin,rotation,gt=z["origin"],z["rotation"],z["box_center_x"]
    with np.load(folder/"physics/trajectory.npz") as z:
        t=z["time_s"];xyz=z["camera_position_m"][0]
        sl=Slerp(t,Rotation.from_quat(z["camera_orientation_wxyz"][0][:,[1,2,3,0]]))
    box=scene["objects"][0];assert box["id"]==3
    local=(origin-scene["world_origin_m"])@np.array(scene["scene_to_world_R"])
    in_room=np.all((np.asarray(scene["bounds_min_m"])<=local)&(local<=scene["bounds_max_m"]),axis=1)
    inside={o["name"]:np.all((np.asarray(o["min_m"])<=local)&(local<=o["max_m"]),axis=1) for o in scene["objects"]}
    certified=classify_box(scene,origin,rotation)
    view=Renderer.from_pose(origin[0],rotation[0],seed,True)
    view.call=load()
    isolated=Renderer.from_pose(origin[0],rotation[0],seed,True)
    isolated.call=view.call
    isolated.boxes[1:]=[2000.,2000.,2000.,2001.,2001.,2001.]
    isolated.bounds=np.array([-1000.,-1000.,-1000.,1000.,1000.,1000.])
    c=Counter();false=Counter();support=Counter()
    for i,state in enumerate(log["rows"]):
        seen=np.isfinite(gt[i])
        if seen:
            support["visible_outside_room"]+=int(not in_room[i])
            continue
        if not in_room[i]:
            reason="camera_outside_optical_room"
        elif inside["box"][i]:
            reason="optical_center_inside_target"
        elif inside["pole"][i] or inside["text_sign"][i]:
            reason="optical_center_inside_other_object"
        elif certified[i]:
            reason="all_target_corners_outside_one_frustum_plane"
        else:
            isolated.paint(origin[i],rotation[i])
            reason="occluded_in_scene" if (isolated.ids==3).any() else "no_pixel_intersects_target_in_isolated_view"
        c[reason]+=1
        if state["target_u_px"] is not None:
            # Compare to every subframe of exactly the photon image fed to the detector.
            center=(i+.5)/30
            q=center+((np.arange(24)+.5)/24-.5)*(state["exposure_ms"]/1000)
            pos=np.column_stack([np.interp(q,t,p) for p in xyz.T])
            any_visible=False
            for p,r in zip(pos,sl(q).as_matrix()):
                view.paint(p,r)
                if (view.ids==3).any():
                    any_visible=True
                    break
            false["target_present_in_at_least_one_integrated_subframe" if any_visible else "target_missing_all_24_integrated_subframes"]+=1
    return dict(clip=clip,arm=arm,failed=False,invisible_partition=dict(c),mask_absent_detector_positive=dict(false),
        optical_geometry_counters=dict(support),all_centers_outside_room=int((~in_room).sum()),
        all_centers_inside_object={k:int(v.sum()) for k,v in inside.items()})


def main():
    design=read(SRC/"design.json")
    assert len(design["order"])==50 and all((SRC/"cases"/("-".join(v))/"load-after.txt").is_file() for v in design["order"])
    rows=[inspect(*p) for p in design["order"]]
    arms={}
    for arm in design["arms"]:
        hit=[r for r in rows if r["arm"]==arm and not r["failed"]]
        a={}
        for k in ("invisible_partition","mask_absent_detector_positive","optical_geometry_counters","all_centers_inside_object"):
            c=Counter()
            for r in hit:c.update(r[k])
            a[k]=dict(c)
        a["all_centers_outside_room"]=sum(r["all_centers_outside_room"] for r in hit)
        arms[arm]=a
    save(ROOT/"optical-geometry.json",dict(arms=arms,by_route=rows))
    print(arms,flush=True)


if __name__=="__main__":
    main()
