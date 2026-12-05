import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

H=Path(__file__).resolve().parent
TRANSFER=H.parent
RUNS=TRANSFER.parent
PHYS=RUNS/"north-star-preview-shape-confirm-v1"
sys.path.insert(0,str(TRANSFER))
from timing import exposure

PATTERNS={"94":(10,10,2,2,2,2,2,2,2,20,20,20),"68":(2,2,2,2,2,2,2,2,2,10,20,20)}
P=np.array([[191.5,-276.,0.],[107.5,0.,-276.],[1.,0.,0.]])
Y,X=np.indices((216,384))
grid=np.stack([X,Y,np.ones_like(X)]).reshape(3,-1)
def read(path):return json.loads(path.read_text())


def clocks(spec):
    path=PHYS/"physical"/spec["clip_id"]
    events=read(path/"wire.json")["events"]
    receipt=next(e for e in events if e["kind"]=="observer")
    payload=bytes.fromhex(receipt["hex"])
    assert len({k["hex"] for k in events})==1 and hashlib.sha256(payload).hexdigest()==receipt["sha256"]
    packet=json.loads(payload); start=packet["apply_sim_s"]
    with np.load(path/"shutter-poses.npz") as z:
        centers=z["center_s"];np.testing.assert_array_equal(z["frame_id"],np.arange(150))
    with np.load(path/"native-events.npz") as z:
        t=z["motor_s"];at=np.isclose(t,start,atol=1e-12,rtol=0);assert at.sum()==1
        assert abs(z["body_request"][at,2].item()-packet["yaw_rad_s"])<1e-6
    first=int(np.flatnonzero(centers<=start+1e-12)[-1]);assert first==spec["first_frame"]
    frames=read(path/"frames.json")["frames"]
    keys={}
    for name,pattern in PATTERNS.items():
        actual=[];public=[];swapped=[];no_receipt=[];blind=[]
        for i,record in enumerate(frames):
            c=record["center_s"];lock=record["lock_s"]
            assert c==centers[i]
            real={"sim_s":receipt["sim_s"],"packet":packet}
            actual.append(exposure(i,lock,real,pattern))
            public.append(pattern[i-first] if first<=i<first+12 else 8)
            swapped.append(exposure(i,lock,{"sim_s":receipt["sim_s"],"packet":dict(packet,yaw_rad_s=packet["yaw_rad_s"]+2.345)},pattern))
            no_receipt.append(exposure(i,lock,None,pattern))
            blind.append(public[-1] if receipt["sim_s"]<=lock+1e-12 else 8)
        assert actual==public==swapped==blind and set(no_receipt)=={8}
        assert actual[first:first+12]==list(pattern)
        keys[name]=dict(exposures=actual[first:first+12],window_dose_ms=sum(actual[first:first+12]),
                        changed_vs_fixed8=int(np.count_nonzero(np.array(actual)!=8)),changes_on_swapping_yaw=int(np.sum(np.array(actual)!=swapped)),
                        changes_vs_public_clock=int(np.sum(np.array(actual)!=public)))
    return dict(first=first,receipt_s=receipt["sim_s"],apply_s=start,first_lock_s=frames[first]["lock_s"],frames=len(frames),policies=keys)


def rays(spec,board,folder):
    clip=spec["clip_id"];first=spec["first_frame"]
    base=TRANSFER/"natural/images"/clip
    dest=folder/clip
    ids=np.load(dest/"id.npy",mmap_mode="r")
    depths=np.load(dest/("depth-window.npy" if (dest/"depth-window.npy").is_file() else "depth.npy"),mmap_mode="r")
    original=np.load(base/"depth-window.npy",mmap_mode="r")
    assert ids.shape==depths.shape==original.shape==(12,216,384)
    with np.load(PHYS/"physical"/clip/"shutter-poses.npz") as z:
        positions=z["center_position"][first:first+12]
        rotations=Rotation.from_quat(z["center_orientation"][first:first+12][:,[1,2,3,0]]).as_matrix()
    sx,sy=np.meshgrid(np.linspace(-.12,.12,13),np.linspace(-.08,.08,9),indexing="ij")
    points=np.array([sx.ravel(),sy.ravel(),np.ones(sx.size)])
    visible=np.ones(117,bool);hits=[];err=0.
    for i,(pos,rot) in enumerate(zip(positions,rotations,strict=True)):
        mat=P@rot.T@np.array([board["right"],board["up"],board["center"]-pos]).T
        xx,yy,iz=np.linalg.solve(mat,grid).reshape(3,216,384)
        pz=1./iz
        mask=(np.abs(xx/iz)<=.12)&(np.abs(yy/iz)<=.08)&(pz>0)&(pz<original[i])
        np.testing.assert_array_equal(mask,ids[i]==7)
        np.testing.assert_array_equal(depths[i][~mask],original[i][~mask])
        assert mask.any()
        err=max(err,float(np.max(np.abs(depths[i][mask]-pz[mask]))))
        assert err<2e-7
        hits.append(int(mask.sum()))
        ux,uy,depth=mat@points
        u,v=np.rint(ux/depth).astype(int),np.rint(uy/depth).astype(int)
        inside=(u>=0)&(u<384)&(v>=0)&(v<216)
        visible &= inside&(depth>0)&(depth<original[i,np.clip(v,0,215),np.clip(u,0,383)])
    return visible,dict(centers=12,board_pixels=hits,max_depth_error_m=err)


def main(folder,dest):
    specs=read(PHYS/"design.json")["clips"]
    if folder is None:
        info={s["clip_id"]:clocks(s) for s in specs}
        out=dict(assigned_centers=sum(r["frames"] for r in info.values()),routes=info)
    else:
        placements=read(TRANSFER/"natural/placements.json")
        out={}
        for fam,p in placements.items():
            board=p.get("chosen")
            if board is None:
                out[fam]=dict(placed=False);continue
            by_route={};common=np.ones(117,bool)
            for s in (v for v in specs if v["family"]==fam):
                visible,row=rays(s,board,folder)
                common&=visible;by_route[s["clip_id"]]=row
            assert int(common.sum())==board["all36_visible"]
            out[fam]=dict(placed=True,common=int(common.sum()),routes=by_route)
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--rendered",type=Path);p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();main(a.rendered,a.output)
