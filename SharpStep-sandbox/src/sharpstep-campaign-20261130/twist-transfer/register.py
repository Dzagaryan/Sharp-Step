from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
old=json.loads((HERE.parent/"twist-forecast/design.json").read_text())
families=[];cases=[]
for i in range(36):
    seed=98987001+i;rng=np.random.default_rng(seed)
    transfer=i%2==1
    if transfer:
        # Positive base and wider lateral/yaw range remain inside ordinary walking commands.
        start=np.round([rng.uniform(.16,.59),rng.uniform(-.13,.13),rng.uniform(-.35,.35)],5)
        sizes=np.round([rng.uniform(.12,.29),rng.uniform(.10,.24),rng.uniform(.29,.70)],5)
    else:
        start=np.round([rng.uniform(.25,.40),rng.uniform(-.055,.055),rng.uniform(-.23,.23)],5)
        sizes=np.round([rng.uniform(.14,.23),rng.uniform(.11,.20),rng.uniform(.37,.60)],5)
    b=round(1.30+.02*((i*11)%24),2);begin=round(b-(.04,.06,.08)[(i//2)%3],2)
    family=f"transfer-{i+1:02d}"
    g=dict(family=family,seed=seed,scene_seed=seed+1000000,baseline=start.tolist(),amplitudes=sizes.tolist(),
        surface=("flat","wave","uneven")[(i//2)%3],apply=b,split="shifted" if transfer else "nominal")
    families.append(g)
    signs=np.array([1 if (i//2//j)%2 else -1 for j in (1,2,4)])
    delta=[np.zeros(3),*[sg*amp*v for amp,v in zip(sizes,np.eye(3)) for sg in (1,-1)],signs*sizes,signs*sizes]
    pose={k:round(rng.uniform(-v,v),5) for k,v in (("x",.17),("y",.17),("yaw",.16))}
    for name,m in zip(("base","xplus","xminus","yplus","yminus","wplus","wminus","mixed","cancel"),delta):
        cmd=np.round(start+m,5)
        packet=dict(plan_id=i,issued_sim_s=begin,apply_sim_s=b,end_sim_s=round(b+.30,2),
            forward_m_s=cmd[0],left_m_s=cmd[1],yaw_rad_s=cmd[2])
        cases.append(dict(g,branch=name,clip_id=family+"-"+name,profile="body-twist",initial_pose=pose,heading_target=None,
            command_waypoints=[[-2,0,0,0],[.2,0,0,0],[.75,*start],[2.45,*start],[3.0,*start]],packet=packet))
for p in HERE.parents[1].rglob("design.json"):
    if HERE in p.parents:continue
    try:q=json.loads(p.read_text())
    except (ValueError,UnicodeError):continue
    if isinstance(q,dict):
        assert {g["seed"] for g in families}.isdisjoint(r.get("seed") for r in q.get("clips",[]) if isinstance(r,dict)),p
old.update(clips=cases,families=families,order=np.random.default_rng(745230).permutation([r["clip_id"] for r in cases]).tolist(),
    repeats=[cases[8]["clip_id"],cases[-2]["clip_id"]])
dst=HERE/"design.json";payload=json.dumps(old,indent=1)+"\n";assert not dst.exists() or dst.read_text()==payload;dst.write_text(payload)
