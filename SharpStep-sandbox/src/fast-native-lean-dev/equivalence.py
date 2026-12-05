"""Check archived full-collector outputs against the lean callback without filling sparse data."""
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
REFERENCE=HERE.parent/"north-star-fast-native-clock-dev-v1"
def pair(folder,rate,live=False):
    reference=REFERENCE/folder.relative_to(HERE)
    with np.load(folder/"actual-actions.npz") as a,np.load(reference/"actual-actions.npz") as b:
        cmd=a["command_body_3"];other=b["command_body_3"]
        different=np.flatnonzero(np.any(cmd!=other,axis=1))
        fork=int(different[0]) if len(different) else None
        if not live:assert fork is None
        stop=3.49 if fork is None else fork*.02
        for k in ("applied_s","raw_actor_12","processed_joint_targets_12","command_body_3"):
            np.testing.assert_array_equal(a[k][:fork],b[k][:fork],err_msg=k)
    checked={}
    with np.load(folder/"physics/trajectory.npz") as a,np.load(reference/"physics/trajectory.npz") as b:
        for k in ("camera_position_m","camera_orientation_wxyz","joint_target_rad","imu","joints","contacts_n","foot_position_b_m","foot_height_m"):
            v,w=a[k][0],b[k][0]
            t=a["time_s"] if len(v)==len(w) else a["diagnostic_time_s"]
            if len(v)!=len(w):w=w[::rate//100]
            mask=t<stop+1e-9
            np.testing.assert_array_equal(v[mask],w[mask],err_msg=k)
            checked[k]=int(mask.sum())
    with np.load(folder/"body-truth.npz") as a,np.load(reference/"body-truth.npz") as b:
        mask=a["time_s"]<stop+1e-9
        for k in ("root_pos_w","root_quat_wxyz","lin_vel_w"):
            np.testing.assert_array_equal(a[k][mask],b[k][mask],err_msg=k)
            checked[k]=int(mask.sum())
    out=dict(fork_tick=fork,identical_actor_writes=174 if fork is None else fork,identical_physics=checked)
    if live:
        def frames(p):return json.loads((p/"vision/camera.json").read_text())["frames"]
        x,y=frames(folder),frames(reference)
        with np.load(folder/"vision/motor-rgb.npz") as a,np.load(reference/"vision/motor-rgb.npz") as b:
            ra=dict(zip(a["frame_id"],a["enhanced_rgb"]));rb=dict(zip(b["frame_id"],b["enhanced_rgb"]))
            same=[];diff=[];unacked=[]
            for i,(v,w) in enumerate(zip(x,y,strict=True)):
                if max(v["close_s"],w["close_s"])>=stop-1e-9:continue
                if v["exposure_ms"]!=w["exposure_ms"]:
                    diff.append(i);continue
                for k in ("clean_sha","raw_sha","enhanced_sha","decision"):
                    assert v[k]==w[k],(folder,i,k)
                if i in ra and i in rb:np.testing.assert_array_equal(ra[i],rb[i]);same.append(i)
                else:unacked.append(i)
            assert len(same)+len(unacked)>=40
            out.update(identical_consumed_rgb=same,unequal_realized_exposure=diff,unpaired_receipts=unacked)
    return out
