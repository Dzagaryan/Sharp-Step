import json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
old=json.loads((D.parent/'north-star-fast-turn-preview-physics-dev-v1/design.json').read_text())
design={k:old[k] for k in ('width','height','fps','sample_hz','control_hz','warmup_s','duration_s','camera_offset_m','observer_transport_ms','train_q75_px192','subframes','light_electrons_per_white_8ms','frames')}
master=26112684531
rng=np.random.default_rng(master)
seeds=rng.choice(np.arange(8200000,8400000),size=9,replace=False)
clips=[];units=[]
for j,seed0 in enumerate(seeds):
    seed=int(seed0);rand=np.random.default_rng(seed);family=f'psf-confirm-{j+1:02d}'
    surface=('flat','wave','uneven')[j%3];sign=1 if j%2==0 else -1
    yaw=round(sign*rand.uniform(.70,.84),3);vx=round(rand.uniform(.36,.44),3)
    pose={a:round(rand.uniform(-w,w),6) for a,w in (('x',.3),('y',.3),('yaw',.2))}
    # Every surface is observed once at each of the three independently fixed episode times.
    f=48+3*((j%3+j//3)%3);motor=round(1.62+(f-48)/30,2)
    waypoints=[[-2,0,0,0],[.32,0,0,0],[.72,.8*vx,0,0],[.82,vx,0,yaw],[round(motor+.58,2),vx,0,yaw],[round(motor+.93,2),vx,0,0],[round(motor+1.43,2),0,0,0],[5,0,0,0]]
    units.append(dict(family=family,seed=seed,terrain=surface,first=f,apply=motor,order=j+1))
    for branch,mul in [('keep',1),('zero',0),('reverse',-1)]:
        clips.append(dict(clip_id=family+'-'+branch,family=family,branch=branch,seed=seed,scene_seed=seed+1000000,surface=surface,profile='fast-turn-confirm',split='prospective',initial_pose=pose,command_waypoints=waypoints,heading_target=None,packet=dict(plan_id=0,issued_sim_s=round(motor-.06,2),apply_sim_s=motor,end_sim_s=round(motor+.48,2),yaw_rad_s=round(mul*yaw,3)),prefix_yaw_rad_s=yaw,first_frame=f))
order=rng.permutation([c['clip_id'] for c in clips]).tolist()
design.update(master_seed=master,clips=clips,families=units,order=order,physical_repeat=clips[0]['clip_id'],exposures_ms=[8,20])
(D/'design.json').write_text(json.dumps(design,indent=1)+'\n')
