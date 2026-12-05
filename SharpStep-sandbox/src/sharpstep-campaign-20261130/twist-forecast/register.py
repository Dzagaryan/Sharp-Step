from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
prior=json.loads((HERE.parent/"command-to-landmark/independent/design.json").read_text())
cases=[];groups=[];names=("base","xplus","xminus","yplus","yminus","wplus","wminus","mixed")
for i in range(48):
    seed=98868001+i
    rng=np.random.default_rng(seed)
    family=f"twist-{i+1:02d}"
    start=np.round([rng.uniform(.25,.40),rng.uniform(-.055,.055),rng.uniform(-.23,.23)],5)
    sizes=np.round([rng.uniform(.14,.23),rng.uniform(.11,.20),rng.uniform(.37,.60)],5)
    signs=np.array([1 if ((i//u)%2) else -1 for u in (1,2,4)])
    t=round(1.30+.02*((i*7)%24),2)
    pose={k:round(rng.uniform(-v,v),5) for k,v in (("x",.17),("y",.17),("yaw",.16))}
    way=[[-2,0,0,0],[.20,0,0,0],[.75,*start],[2.45,*start],[3.,*start]]
    group=dict(family=family,seed=seed,scene_seed=seed+1000000,surface=("flat","wave","uneven")[i%3],
        baseline=start.tolist(),amplitudes=sizes.tolist(),split="dev" if i<24 else "test",apply=t)
    groups.append(group)
    perturbations=[np.zeros(3),*[sign*sz*axis for sz,axis in zip(sizes,np.eye(3)) for sign in (1,-1)],sizes*signs]
    for b,delta in zip(names,perturbations):
        cmd=np.round(start+delta,5)
        packet=dict(plan_id=i,issued_sim_s=round(t-.06,2),apply_sim_s=t,end_sim_s=round(t+.30,2),
                    forward_m_s=cmd[0],left_m_s=cmd[1],yaw_rad_s=cmd[2])
        cases.append(dict(group,clip_id=family+"-"+b,branch=b,profile="body-twist",command_waypoints=way,
            heading_target=None,initial_pose=pose,packet=packet))
for path in HERE.parents[1].rglob("design.json"):
    if HERE in path.parents:
        continue
    try:
        o=json.loads(path.read_text())
    except (ValueError,UnicodeError):
        continue
    if isinstance(o,dict):
        assert {s["seed"] for s in groups}.isdisjoint(c.get("seed") for c in o.get("clips",[]) if isinstance(c,dict)),path
prior.update(duration_s=2.40,clips=cases,families=groups,
    order=np.random.default_rng(376814).permutation([s["clip_id"] for s in cases]).tolist(),
    repeats=[cases[0]["clip_id"],cases[8*24+7]["clip_id"]])
prior.pop("repeat",None)
dst=HERE/"design.json";data=json.dumps(prior,indent=1)+"\n"
assert not dst.exists() or dst.read_text()==data
dst.write_text(data)
