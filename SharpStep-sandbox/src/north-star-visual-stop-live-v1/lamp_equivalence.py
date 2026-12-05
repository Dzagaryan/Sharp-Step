"""Prove concurrent material rendering and tile photon conversion on previously recorded true poses."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from live_optics import LiveLamp,PARENT
from optical import LampWorld,digest,to_uint8,TileNoise,filter_rgb
ROOT=Path(__file__).resolve().parent;DEV=PARENT/"north-star-visual-stop-dev-v1"
read=lambda p:json.loads(p.read_text())

def one(case):
    c=read(case/"vision/camera.json");w=read(case/"vision/lamp-optics.json")
    args=c["seed"],w["scheduled_state"],w["switch_s"]
    material=LiveLamp(*args);native=LampWorld(*args)
    noise=TileNoise(c["seed"],1000,"parallel",pin=False)
    results=[]
    with np.load(case/"physics/trajectory.npz") as f:t=f["time_s"];p=f["camera_position_m"][0];q=f["camera_orientation_wxyz"][0]
    with np.load(case/"vision/camera.npz") as f:raw=f["raw_rgb"][41:44];old=f["enhanced_rgb"][41:44]
    rot=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j,i in enumerate((41,42,43)):
            subs=(i+.5)/30+((np.arange(24)+.5)/24-.5)*.008
            xyz=np.column_stack([np.interp(subs,t,x) for x in p.T]);r=rot(subs).as_matrix()
            gold,states,areas=native.acquire(subs,xyz,r)
            submitted=[pool.submit(material.paint_one,tm,x,rr) for tm,x,rr in zip(subs,xyz,r)]
            pics=[f.result() for f in submitted]
            assert len(set(x.ctypes.data for x in pics))==24
            total=np.zeros_like(gold)
            for rgb in pics:total+=rgb
            total/=24
            assert np.array_equal(total,gold)
            view=material.view_at(subs[0]);view.paint(xyz[0],r[0])
            assert np.array_equal(view.linear,pics[0])
            assert not any(np.shares_memory(view.linear,x) for x in pics)
            noise.prepare(i,8);noisy=noise.acquire(total,i,8);out=filter_rgb(noisy,1000,8)
            assert np.array_equal(noisy,raw[j]) and np.array_equal(out,old[j])
            assert digest(to_uint8(total))==w["frames"][i]["clean_sha256"]
            results.append(dict(frame_id=i,stop_subframes=sum(states),area_min=min(areas),linear_bit_exact=True,
                noisy_sha256=digest(noisy),enhanced_sha256=digest(out),stored_sha_match=True))
    noise.close()
    return dict(case=case.name,frames=results)
if __name__=="__main__":
    cases=[one(DEV/"cases"/f"stop-{s:02d}-{mode}") for s in (1,2,3) for mode in ("d0","go")]
    (ROOT/"lamp-equivalence.json").write_text(json.dumps(dict(cases=cases,frames=18,subframes=432,all_passed=True),indent=2)+"\n")
    print("18/18 nominal frames, all native/archive SHA matched")
