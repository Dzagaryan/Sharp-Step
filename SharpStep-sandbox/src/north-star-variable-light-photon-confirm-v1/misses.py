"""Read every genuine STOP miss and its matched GO, retaining the logged sequence of 50-Hz receipt slots."""
import argparse,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main(out):
    r=read(ROOT/"results.json");d=read(ROOT/"design.json");detail={}
    for n,b,a,k in d["order"]:
        if k!="stop":continue
        row=r["routes"]["/".join((n,k,a))]
        if row["timely"]:continue
        sp=ROOT/"cases"/"-".join((n,b,a,"stop"));gp=ROOT/"cases"/"-".join((n,b,a,"go"))
        sf=read(sp/"vision/camera.json")["frames"];gf=read(gp/"vision/camera.json")["frames"]
        q=dict(first_visible_red=row["first_red"],actual_stop=row["stop"],end_safe_prefix=row["last_safe"],
               omit_extra_cm=row["omit_extra_cm"],actual_extra_cm=row["extra_cm"])
        for key in ("raw_sha","consumer_rgb_sha256","decision","ack_native_s"):
            q[key+"_equal_frames"]=sum(x[key]==y[key] for x,y in zip(sf,gf,strict=True))
        arrays={}
        for filename,keys in (("actual-actions.npz",("raw_actor_12","processed_joint_targets_12","command_body_3")),
                              ("body-truth.npz",("root_pos_w","root_quat_wxyz","lin_vel_w")),
                              ("physics/trajectory.npz",("camera_position_m","camera_orientation_wxyz"))):
            with np.load(sp/filename) as s,np.load(gp/filename) as g:
                arrays.update({field:bool(np.array_equal(s[field],g[field])) for field in keys})
        q["stop_go_native_arrays_equal"]=arrays
        detail["/".join((n,a))]=q
    out.mkdir(parents=True,exist_ok=True)
    (out/"misses.json").write_text(json.dumps(detail,indent=1)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=ROOT);main(p.parse_args().out)
