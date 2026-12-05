"""Prespecify every independent world, branch, order and clock before physics."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

H=Path(__file__).resolve().parent
R=H.parents[1]
read=lambda p:json.loads(p.read_text())
old=read(R/"north-star-preview-shape-confirm-v1/design.json")
design={k:old[k] for k in ("width","height","fps","sample_hz","control_hz","warmup_s","duration_s","camera_offset_m",
                            "observer_transport_ms","train_q75_px192","subframes","light_electrons_per_white_8ms","frames")}
historical=read(H.parent/"fast-imu/summary.json")["subsets"]["all"]["fast-pre"]["w2_mse"]
sd=np.std(list(historical["plan_gain_by_family"].values()),ddof=1)
min_n=next(n for n in range(3,80) if t.ppf(.975,n-1)*sd/np.sqrt(n)<=.025)
assert min_n==13
master=202611281856071
rng=np.random.default_rng(master)
new=rng.choice(np.arange(461050000,461080000),18,replace=False).tolist()
previous=set()
for file in (R/"go2-gs-corpus-v1/design.json",R/"north-star-fast-turn-preview-physics-dev-v1/design.json",
             R/"north-star-preview-shape-confirm-v1/design.json",H.parent/"rgb-confirm/design.json"):
    previous.update(x["seed"] for x in read(file)["clips"])
assert not set(new)&previous
specs=[]
families=[]
for j,seed in enumerate(new):
    rep=j//9
    surf=("flat","wave","uneven")[j%3]
    phase=(j//3+j%3)%3
    motor=round((1.66,1.62,1.68)[phase]+.1*((j%3+rep)%3),2)
    centers=(np.arange(150)+.5)/30
    first=int(np.argmin(np.abs(centers-motor)))
    diff=float((centers[first]-motor)*1000)
    np.testing.assert_allclose(diff,(-10,-10/3,10/3)[phase],atol=1e-10)
    gen=np.random.default_rng(seed)
    fam=f"fast-rq1-{j+1:02d}"
    sign=1 if (j%2)==0 else -1
    yaw=round(sign*gen.uniform(.70,.84),3)
    vx=round(gen.uniform(.36,.44),3)
    pose={a:round(gen.uniform(-v,v),6) for a,v in (("x",.3),("y",.3),("yaw",.2))}
    waypoints=[[-2,0,0,0],[.32,0,0,0],[.72,.8*vx,0,0],[.82,vx,0,yaw],[round(motor+.58,2),vx,0,yaw],
               [round(motor+.93,2),vx,0,0],[round(motor+1.43,2),0,0,0],[5,0,0,0]]
    families.append(dict(family=fam,seed=seed,terrain=surf,first=first,apply=motor,phase=phase,
                         first_center_minus_apply_ms=diff))
    for branch,mul in (("keep",1),("zero",0),("reverse",-1)):
        specs.append(dict(clip_id=f"{fam}-{branch}",family=fam,seed=seed,scene_seed=seed+1000000,
                          surface=surf,branch=branch,profile="fast-turn-confirm",split="prospective-fast-imu",
                          first_frame=first,heading_target=None,initial_pose=pose,command_waypoints=waypoints,
                          packet=dict(plan_id=0,issued_sim_s=round(motor-.06,2),apply_sim_s=motor,
                                      end_sim_s=round(motor+.48,2),yaw_rad_s=round(yaw*mul,3))))
design.update(master_seed=master,clips=specs,families=families,
              order=rng.permutation([v["clip_id"] for v in specs]).tolist(),repeat=specs[0]["clip_id"],
              precision=dict(pilot_sd=float(sd),target_halfwidth=.025,min_n=min_n,n=18,
                             planned_halfwidth=float(t.ppf(.975,17)*sd/np.sqrt(18))))
(H/"design.json").write_text(json.dumps(design,indent=2,allow_nan=False)+"\n")
