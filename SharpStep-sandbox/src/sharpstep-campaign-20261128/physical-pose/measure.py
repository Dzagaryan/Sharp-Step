"""Apply the four frozen methods without sharing the angular reference with visual PnP."""
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from data import CAMPAIGN,HERE,SLOTS,STARTS,load,calibration,save
from geometry import references,solve_window
sys.path.insert(0,str(CAMPAIGN/"photon-first"))
from noisy_rgb import NoisyRGBRestorer,cal
sys.path.insert(0,str(CAMPAIGN/"published-optics"))
import compare
from published import gyro_helpers


def open_file(path):
    # Input anchors were byte-checked by the decoder and archived separately per side.
    deadline=time.monotonic()+7200
    while time.monotonic()<deadline:
        try:
            with np.load(path) as z:
                return dict(z)
        except (FileNotFoundError,EOFError):
            time.sleep(1)
        except Exception as e:
            import zipfile
            if not isinstance(e,(ValueError,zipfile.BadZipFile)):
                raise
            time.sleep(1)
    raise FileNotFoundError(path)


def physical_field(data,stamp,side,rig):
    h,w=rig["size"][1],rig["size"][0]
    cutoff=np.searchsorted(data["imu_t"],stamp+1e-10,side="right")
    assert cutoff>=3
    # Only the local interpolation support and actual arrived observations enter.
    lo=np.searchsorted(data["imu_t"],stamp-.005,side="left")-1
    ts=data["imu_t"][lo:cutoff];omega=data["gyro"][lo:cutoff]@rig["axes"][side].T
    assert ts[0]<=stamp-.005 and ts[-1]<=stamp+1e-10
    grid=np.linspace(stamp-.005,stamp,h+1)
    interpolated=np.stack([np.interp(grid,ts,v) for v in omega.T],axis=1)
    helper=gyro_helpers()
    rot=helper.computeRotations(interpolated,grid)[:,:,-1]
    # Published global-shutter convention with calibrated rectified intrinsics.
    pair=np.concatenate([np.repeat(np.eye(3)[:,:,None],h,axis=2),np.repeat(rot[:,:,None],h,axis=2)],axis=2)
    return np.stack(helper.computeBlurfield(pair,rig["K"][side],h,h,w))


@torch.inference_mode()
def apply(arm,img,stamp,side,model,data,rig):
    if arm=="deepgyro":
        gray=cv2.remap(img,*rig["maps"][side],cv2.INTER_LINEAR)
        rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        guide=physical_field(data,stamp,side,rig)
        x=torch.cat((torch.from_numpy(rgb).permute(2,0,1),torch.from_numpy(guide)),dim=0).float()/255
        y=model(x[None].contiguous(memory_format=torch.channels_last))[0].permute(1,2,0).numpy()
        assert np.isfinite(y).all()
        return cv2.cvtColor(np.rint(255*np.clip(y,0,1)).astype("u1"),cv2.COLOR_RGB2GRAY)
    if arm=="raw":
        pre=img
    else:
        rgb=cv2.cvtColor(img,cv2.COLOR_GRAY2RGB)
        out=cal.base_rgb(rgb,True) if arm=="photon" else model(rgb)
        pre=cv2.cvtColor(out,cv2.COLOR_RGB2GRAY)
    return cv2.remap(pre,*rig["maps"][side],cv2.INTER_LINEAR)


def score(ride,b,arms,models):
    data,blocks,_=load(ride)
    rig=calibration(data,ride)
    left=open_file(HERE/"frames"/f"{ride}-left-{b}.npz")
    right=open_file(HERE/"frames"/f"{ride}-right-{b}.npz")
    for arm in arms:
        dest=Path("records")/f"{ride}-{b}-{arm}.json"
        if (HERE/dest).exists():
            continue
        out=[]
        for j,slot in enumerate(STARTS):
            ii=np.arange(12)+j*12
            ts=left["time_s"][ii];rt=right["time_s"][j]
            assert np.max(np.abs(np.diff(ts)-1/30))<.008 and abs(rt-ts[0])<.002
            leftseq=[apply(arm,left["gray"][i],left["time_s"][i],0,models.get(arm),data,rig) for i in ii]
            side=apply(arm,right["gray"][j],rt,1,models.get(arm),data,rig)
            sol=solve_window(leftseq,side,rig)
            out.append(dict(ride=ride,block=b,slot=int(slot),arm=arm,block_start_s=blocks[b].start_s,
                            left_ids=left["frame_id"][ii].tolist(),left_s=ts.tolist(),
                            right_id=int(right["frame_id"][j]),right_s=float(rt),solution=sol,
                            references=references(data,ts,rig["axes"][0])))
        save(dest,out);print(ride,b,arm,flush=True)


if __name__=="__main__":
    assert (HERE/"synthetic.json").is_file()
    cv2.setNumThreads(1)
    args=sys.argv[1:]
    group, lane, total, threads=args[0],*map(int,args[1:])
    arms=("raw","photon","first_blind") if group=="visual" else ("deepgyro",)
    torch.set_num_threads(threads)
    models={"deepgyro":compare.models(["gyro"])["gyro"]} if group=="deepgyro" else {"first_blind":NoisyRGBRestorer()}
    assignments=[(ride,i) for ride in ("calibration","holdout") for i in range(6)]
    for ride,block in assignments[lane::total]:
        score(ride,block,arms,models)
