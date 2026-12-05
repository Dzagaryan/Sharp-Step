from pathlib import Path
import hashlib
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def checksum(z,names,idx):
    a=hashlib.sha256()
    for k in names:
        a.update(np.ascontiguousarray(z[k][0,idx]).tobytes())
    return a.hexdigest()
def main():
    d=json.loads((HERE/"design.json").read_text())
    fields=("camera_position_m","camera_orientation_wxyz","imu","joints","contacts_n","foot_position_b_m")
    audit=[]
    for group in d["families"]:
        specs=[v for v in d["clips"] if v["family"]==group["family"]]
        dig=[];poses=[];commands=[]
        for s in specs:
            root=HERE/"physical"/s["clip_id"]
            with np.load(root/"physics/trajectory.npz") as z,np.load(root/"actor.npz") as a:
                times=z["time_s"];prior=times<group["apply"]-1e-8
                dig.append(checksum(z,fields+("joint_target_rad",),prior))
                idx=np.argmin(abs(times-group["apply"]));poses.append(checksum(z,fields[:2],idx))
                motor=np.argmin(abs(a["t"]-group["apply"]));commands.append(a["joints"][motor])
        assert len(set(dig))==len(set(poses))==1,group["family"]
        span=np.linalg.norm(np.stack(commands)-commands[0],axis=1)
        assert (span[1:]>1e-7).all(),group["family"]
        audit.append(dict(id=group["family"],identical_through_preceding_physics_sample=True,
            equal_camera_pose_at_first_changed_motor_write=True,smallest_joint_target_change_rad=float(span[1:].min())))
    repeated={}
    for key in d["repeats"]:
        earlier=HERE/"physical"/key;later=HERE/"repeat"/key
        outcome={}
        for name in ("physics/trajectory.npz","actor.npz"):
            with np.load(earlier/name) as a,np.load(later/name) as b:
                assert a.files==b.files
                unequal=[k for k in a.files if not np.array_equal(a[k],b[k])]
                assert not unequal,(key,unequal)
                outcome[name]=dict(arrays=len(a.files),exactly_equal=True)
        repeated[key]=outcome
    (HERE/"mechanical-verification.json").write_text(json.dumps(dict(families=audit,repeats=repeated),indent=1)+"\n")
if __name__=="__main__":
    main()
