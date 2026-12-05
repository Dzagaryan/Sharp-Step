from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parents[2]
old=json.loads((RUNS/"sharpstep-campaign-20261128/forecast-confirm/design.json").read_text())
cases=[]; fams=[]
seeds=set(range(96782001,96782037))
for f in RUNS.rglob("design.json"):
    if HERE in f.parents:
        continue
    try:
        z=json.loads(f.read_text())
    except (ValueError,UnicodeError):
        continue
    if isinstance(z,dict):
        assert seeds.isdisjoint(s.get("seed") for s in z.get("clips",[]) if isinstance(s,dict))
for i,seed in enumerate(sorted(seeds)):
    j=i%18
    donor=old["clips"][3*j]
    gen=np.random.default_rng(seed)
    sign=(-1)**i
    interval=(.70,.84) if i<18 else ((.48,.66) if (j//2+j%2)%2==0 else (.86,.98))
    yaw=round(sign*gen.uniform(*interval),3)
    speed=round(gen.uniform(.34,.45),3)
    b=donor["packet"]["apply_sim_s"]
    first=donor["first_frame"]
    fam=f"visual-fork-{i+1:02}"
    pos={k:round(gen.uniform(-v,v),6) for k,v in (("x",.25),("y",.25),("yaw",.2))}
    donor_yaw=donor["packet"]["yaw_rad_s"]
    way=[[sec, round(vx/donor["command_waypoints"][4][1]*speed,4) if vx else 0., vy,
          round(y/donor_yaw*yaw,3) if y else 0.]
         for sec,vx,vy,y in donor["command_waypoints"]]
    fams.append(dict(family=fam,seed=seed,surface=donor["surface"],range="nominal" if i<18 else "changed",apply_s=b))
    for branch,mul in (("keep",1),("zero",0),("reverse",-1)):
        cases.append(dict(donor,family=fam,clip_id=fam+"-"+branch,branch=branch,seed=seed,
            scene_seed=seed+1000000,initial_pose=pos,command_waypoints=way,prefix_yaw_rad_s=yaw,
            packet=dict(donor["packet"],yaw_rad_s=round(mul*yaw,3)),split="prospective-landmark"))
old.update(clips=cases,families=fams,master_seed=385762,order=np.random.default_rng(385762).permutation(
    [s["clip_id"] for s in cases]).tolist(),repeat=cases[0]["clip_id"])
old.pop("precision",None)
dst=HERE/"design.json";data=json.dumps(old,indent=1)+"\n"
assert not dst.exists() or dst.read_text()==data
dst.write_text(data)
