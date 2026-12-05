"""Regenerate both physical exposures on the observed fast-S trajectory and verify the delivered stream."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
SOURCE=RUNS/"north-star-acquisition-confirm-v1"
sys.path.insert(0,str(RUNS/"north-star-dense-commands-optics-v1"))
from optics import Camera,baseline,load_motion,streams,predict,fp,to_uint8

def read(p):
    return json.loads(p.read_text())
def paths(route,arm):
    branch=next(b for n,b in read(SOURCE/"design.json")["assignments"] if n==route)
    return SOURCE/"cases"/f"{route}-{branch}-{arm}-stop"
def motor_tick(center,ms):
    complete=np.ceil((center+ms/2000)*200-1.e-8)/200
    return np.ceil((complete+.001)*50-1.e-8).astype(int)

def build(route,dest):
    case=paths(route,"Sm6x")
    p=paths(route,"Pm6x")
    material=read(case/"controller.json")["signal_s"]
    ident=read(case/"identity.json")
    rows=read(case/"vision/camera.json")
    seen,=[e for e in read(p/"bus.json")["events"] if e["kind"]=="observer_received"]
    issued,=[e for e in read(case/"bus.json")["events"] if e["kind"]=="issued"]
    assert seen["packet"]==issued["packet"] and abs(seen["sim_s"]-issued["sim_s"]-.005)<1e-8
    _,pose=load_motion(case)
    with np.load(case/"physics/trajectory.npz") as z, np.load(case/"actual-actions.npz") as a:
        ch=streams(z["time_s"],z["imu"][0],z["joints"][0],z["contacts_n"][0],
                   a["applied_s"],a["command_body_3"],a["applied_s"],a["processed_joint_targets_12"])
        actor_sha=[fp(v) for v in a["raw_actor_12"]]
    center=np.array([r["center_s"] for r in rows["frames"]])
    np.testing.assert_allclose(center,(np.arange(102)+.5)/30-.006,atol=1e-9)
    pos,rot=pose(center)
    cache={k:[] for k in ("raw2","raw8","sharp","depth","ms_S","ms_P","ms_C","post_S","post_C","cutoff")}
    camera=Camera(ident["scene_seed"],"stop",material,1)
    try:
        for i,frame in enumerate(rows["frames"]):
            prep=rows["preparations"][str(i)]
            lock=prep["native_lock_s"];sensor=frame["exposure_ms"]
            s,valid=predict(ch,"S",lock,True,False)
            c,ready=predict(ch,"C",lock,True,False)
            old_short=bool(valid and baseline.old.proxy(s)>=baseline.CUT["S"]["published_threshold"])
            full_short=bool(ready and baseline.old.proxy(c)>=baseline.CUT["C"]["published_threshold"])
            assert sensor==(2 if old_short else 8) and not prep["candidate"]["plan_override"]
            plan=seen["packet"]
            active=seen["sim_s"]<=lock+1e-10 and plan["apply_sim_s"]<=center[i]<plan["end_sim_s"] and plan["yaw_rad_s"]!=0
            cache["ms_S"].append(sensor);cache["ms_P"].append(2 if old_short or active else 8)
            cache["ms_C"].append(2 if full_short else 8);cache["cutoff"].append(lock)
            for mode in ("S","C"):
                post,_=predict(ch,mode,lock,True,True)
                cache["post_"+mode].append(post)
            camera.world.view.atlas=camera.world.atlas["stop" if center[i]>=material else "go"]
            camera.world.view.paint(pos[i],rot[i]);cache["sharp"].append(to_uint8(camera.world.view.linear))
            cache["depth"].append(camera.world.view.depth.copy())
            for ms in (2,8):
                raw,clean=camera.image(pose,center[i],ms,i,independent=i in (0,53,101))
                if ms==sensor:
                    assert clean==frame["clean_sha"] and fp(raw)==frame["raw_sha"],(i,ms,"linear/raw")
                    delivered=baseline.post_image(raw,ms,cache["post_S"][-1])
                    assert fp(delivered)==frame["enhanced_sha"]==frame["consumer_rgb_sha256"]
                    assert actor_sha[round(frame["ack_native_s"]*50)]==frame["ack_actor_sha256"]
                cache[f"raw{ms}"].append(raw)
    finally:
        camera.close()
    cache.update(pos=pos,rot=rot,center=center,phase_short=motor_tick(center,2)<motor_tick(center,8))
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/(route+".tmp")).open("wb") as f:
        np.savez(f,**{k:np.asarray(v) for k,v in cache.items()})
    (dest/(route+".tmp")).replace(dest/(route+".npz"))
    print(route,len(center),"matched restored RGB and 12D",flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("route",nargs="*")
    ap.add_argument("--output",type=Path,default=ROOT/"cache")
    args=ap.parse_args()
    for name in args.route or [r for r,b in read(SOURCE/"design.json")["assignments"]]:
        build(name,args.output)
