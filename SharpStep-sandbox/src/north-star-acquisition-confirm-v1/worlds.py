"""Verify that each of the 240 episodes instantiated its assigned simulator and body state."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(path): return json.loads(path.read_text())
def fp(values): return sha256(np.ascontiguousarray(values)).hexdigest()

def main():
    design=read(ROOT/"design.json")
    design_hash=sha256((ROOT/"design.json").read_bytes()).hexdigest()
    clips={s["clip_id"]:s for s in design["clips"]}
    docs=defaultdict(list)
    for family,key in (("cases","order"),("clock","calibration")):
        for row in design[key]:
            name,branch=row[:2]
            s=clips[name]
            folder=ROOT/family/"-".join(map(str,row))
            assert (folder/"finished.txt").is_file()
            ident=read(folder/"identity.json");m=read(folder/"physics/metadata.json");p=m["provenance"]
            assert ident["route"]==m["clip_id"]==name and ident["branch"]==branch
            assert m["seed"]==s["seed"]==ident["seed"]==m["surface_seed"] and ident["scene_seed"]==s["scene_seed"]
            assert m["initial_pose"]==s["initial_pose"] and m["command_waypoints"]==s["command_waypoints"]
            assert m["robot"]=="Unitree Go2" and m["terrain_id"]==s["surface"] and p["physics"]=="PhysX CPU"
            assert m["warmup_s"]==2 and m["reset_environments"]==[]
            assert p["design_sha256"]==design_hash and m["sample_dt_s"]==1/design["sample_hz"] and m["controller_dt_s"]==1/design["control_hz"]
            with np.load(folder/"actual-actions.npz") as a,np.load(folder/"body-truth.npz") as b:
                v=a["command_body_3"];u=a["raw_actor_12"];j=a["processed_joint_targets_12"]
                assert v.shape==(174,3) and u.shape==j.shape==(174,12)
                assert np.all(np.isfinite(u)) and np.all(np.isfinite(j))
                np.testing.assert_allclose(v[0],[s["speed"],0,0],atol=1e-7,rtol=0)
                start={k:fp(b[k][0]) for k in ("root_pos_w","root_quat_wxyz","lin_vel_w")}
                start.update(actor12=fp(u[0]),joint_targets12=fp(j[0]))
                start_xyz=b["root_pos_w"][0].tolist()
            docs[name].append(dict(source=str(folder.relative_to(ROOT)),first_tick=start,world_start_xyz_m=start_xyz,
                actor_rows=len(u),design_sha256=design_hash,robot_sha=p["robot_manifest_sha256"],actor_sha=p["policy_sha256"],
                isaac=p["isaac_sim"],isaaclab=p["isaaclab_package"],physics=p["physics"]))
    assert all(len(rows)==20 and len({json.dumps(r["first_tick"],sort_keys=True) for r in rows})==1 for rows in docs.values())
    assert len({json.dumps(rs[0]["first_tick"],sort_keys=True) for rs in docs.values()})==12
    assert len({(r["robot_sha"],r["actor_sha"],r["isaac"],r["isaaclab"],r["physics"]) for rs in docs.values() for r in rs})==1
    (ROOT/"worlds.json").write_text(json.dumps(dict(states=len(docs),episodes=sum(map(len,docs.values())),
                                  actuator_rows=sum(r["actor_rows"] for rs in docs.values() for r in rs),routes=docs),
                                  indent=1,allow_nan=False)+"\n")
if __name__=="__main__": main()
