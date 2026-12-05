"""Reconstruction from actual native pose and motor records. Physical time in integer 5-ms ticks."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ARCHIVES = dict(dev=HERE.parent / "north-star-mixed-material-native-dev-v1",
                confirm=HERE.parent / "north-star-mixed-material-phase-confirm-v1")
SIGN = {"red": -1, "green": 1, "none": None}
def read(p):
    return json.loads(p.read_text())

def reconstruct(camera, q, offset, alternate):
    q = np.array(q, dtype=float)
    q /= np.linalg.norm(q, axis=1)[:, None]
    w, x, y, z = q.T
    if alternate:
        rotation = Rotation.from_quat(q[:, [1,2,3,0]])
        mount = rotation.apply(offset)
        forward = rotation.apply([1.,0.,0.])
        heading = np.arctan2(forward[:,1], forward[:,0])
    else:
        v = q[:,1:]
        v_cross = 2 * np.cross(v, offset)
        mount = offset + w[:,None] * v_cross + np.cross(v, v_cross)
        heading = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return camera-mount, np.rad2deg(np.unwrap(heading))

def first_diff(a,b):
    assert a.shape==b.shape
    difference = (a!=b).reshape(len(a),-1).any(axis=1)
    return int(np.flatnonzero(difference)[0]) if difference.any() else None

def gather(root, route, kind, arm, offset, alternate):
    directory=root/"cases"/f"{route}-{kind}-{arm}"
    assert (directory/"finished.txt").is_file()
    witness=read(directory/"material-witness.json")
    cue=round(witness["native_s"]*200)
    assert abs(cue/200-witness["native_s"])<1e-9
    assert (witness["before_rgb"]==witness["after_rgb"]) == (kind=="none")
    acts=read(directory/"events.json")["acts"]
    with np.load(directory/"actors.npz") as a:
        motors={k:a[k] for k in ("raw_actor","joint_target","body_request")}
        mt=a["time_s"]
    with np.load(directory/"physics/trajectory.npz") as v:
        tt=v["time_s"]
        camera=v["camera_position_m"][0]
        orientation=v["camera_orientation_wxyz"][0]
        np.testing.assert_array_equal(v["joint_target_issued_rad"][0,1:],motors["joint_target"])
        np.testing.assert_array_equal(v["body_command_m_s_rad_s"][0,1:],motors["body_request"])
        np.testing.assert_array_equal(v["joint_target_issued_s"],v["joint_target_applied_s"])
        np.testing.assert_allclose(v["joint_target_applied_s"][1:],mt,atol=1e-9,rtol=0)
    np.testing.assert_allclose(tt,np.arange(len(tt))/200,rtol=0,atol=1e-9)
    np.testing.assert_allclose(mt,np.arange(len(mt))/50,rtol=0,atol=1e-9)
    assert len(acts)==len(mt)
    for i,a in enumerate(acts):
        assert a["tick"]==i and abs(a["sim"]-mt[i])<1e-9 and a["applied_host"]>=a["issued_host"]
    event=next((a for a in acts if a["signal_active"]),None)
    src=None
    if event is None:
        status="quiet" if kind=="none" else "miss"
    else:
        with np.load(directory/"vision/frames.npz") as pic:
            subframes=pic["subframe_s"][event["selected"]]
        assert len(subframes)==24
        count=int((subframes>=cue/200-1e-12).sum()) if kind!="none" else 0
        applied=event["tick"]
        sign=event["signal_sign"]
        assert sign in ("red","green") and abs(motors["body_request"][applied,2]-.3*SIGN[sign])<1e-7
        src={"tick":applied,"frame":event["selected"],"sign":sign,"new_subsamples":count}
        status=("false_positive" if kind=="none" else "premature" if count==0 else "wrong" if sign!=kind else "correct")
    base,yaw=reconstruct(camera,orientation,offset,alternate)
    return dict(status=status,event=src,cue=cue,pose=np.column_stack([camera,orientation]),base=base,
                yaw=yaw,selected=np.array([a["selected"] if a["selected"] is not None else -1 for a in acts]),**motors)

def snapshots(m,p,start,t,sgn):
    dy={a:float(r["yaw"][t]-r["yaw"][start]) for a,r in (("M",m),("P",p))}
    delta=dy["M"]-dy["P"]
    pos={a:r["base"][t] for a,r in (("M",m),("P",p))}
    gap=1000*(pos["M"]-pos["P"])
    start_gap=1000*(m["base"][start]-p["base"][start])
    drift=gap-start_gap
    return dict(time_s=t/200,elapsed_ms=(t-start)*5,heading_deg={a:float(r["yaw"][t]) for a,r in (("M",m),("P",p))},
                yaw_motion_deg=dy,delta_motion_M_minus_P_deg=delta,signed_delta_M_minus_P_deg=None if sgn is None else sgn*delta,
                heading_gap_M_minus_P_deg=float(m["yaw"][t]-p["yaw"][t]),world_position_m={a:v.tolist() for a,v in pos.items()},
                position_gap_M_minus_P_mm=gap.tolist(),xy_separation_mm=float(np.linalg.norm(gap[:2])),
                xy_displacement_difference_mm=float(np.linalg.norm(drift[:2])))
def pair(root,route,kind,offset,alternate):
    m,p=[gather(root,route,kind,a,offset,alternate) for a in ("M0","P0")]
    assert m["cue"]==p["cue"]
    times={a:r["event"]["tick"]*4 for a,r in (("M",m),("P",p)) if r["status"]=="correct"}
    t0=min(times.values(),default=m["cue"])
    t1=max(times.values()) if len(times)==2 else None
    direction=("equal" if times.get("M")==times.get("P") else "M" if times["M"]<times["P"] else "P") if t1 is not None else "unpaired"
    diff={k:first_diff(m[k],p[k]) for k in ("pose","raw_actor","joint_target","body_request","selected")}
    def in_window(k):
        if t1 is None or t1==t0: return None
        change=(m[k]!=p[k]).any(axis=1)
        candidates=np.flatnonzero(change & (np.arange(len(change))*4 >= t0) & (np.arange(len(change))*4 < t1))
        return None if len(candidates)==0 else int(candidates[0])
    prefix=(diff["pose"] is None or diff["pose"]>t0) and all(diff[k] is None or diff[k]*4>=t0 for k in ("raw_actor","joint_target","body_request"))
    q={name:snapshots(m,p,t0,t,SIGN[kind]) for name,t in (("start",t0),("later_action",t1),("plus100",t0+20),("plus300",t0+60)) if t is not None}
    signed=None if t1 is None else q["later_action"]["signed_delta_M_minus_P_deg"]*(-1 if direction=="P" else 1)
    return dict(route=route,color=kind,status={"M":m["status"],"P":p["status"]},source={"M":m["event"],"P":p["event"]},
                earlier=direction,t0_s=t0/200,t1_s=None if t1 is None else t1/200,anchor="first_correct" if times else "material_write",
                equal_physical_prefix=prefix,equal_selected_prefix=diff["selected"] is None or diff["selected"]*4>=t0,
                first_different_physical_pose_s=diff["pose"]/200 if diff["pose"] is not None else None,
                first_difference=diff,first_raw12_in_interval=in_window("raw_actor"),first_targets12_in_interval=in_window("joint_target"),
                signed_early_minus_late_at_later_action_deg=signed,snapshots=q)

def execute(cohort,out,alternate):
    root=ARCHIVES[cohort]
    if cohort=="confirm" and (not (HERE/"confirm-unblinded-utc.txt").is_file() or not (root/"station-released-utc.txt").is_file()):
        raise RuntimeError("Waiting for the owner's explicit opening of all 80 records")
    design=read(root/"design.json")
    cases=design["main_order"]
    assert len(cases)==(24 if cohort=="dev" else 80)
    assignments=sorted({(a,b) for a,b,_ in cases})
    assert len(assignments)*2==len(cases)
    rows=[pair(root,a,b,np.asarray(design["camera_offset_m"]),alternate) for a,b in assignments]
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(dict(cohort=cohort,n_pairs=len(rows),cases=len(cases),pairs=rows),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cohort",choices=list(ARCHIVES));p.add_argument("out",type=Path);p.add_argument("--alternate",action="store_true")
    a=p.parse_args();execute(a.cohort,a.out,a.alternate)
