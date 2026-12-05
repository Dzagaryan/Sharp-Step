from pathlib import Path
import json
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[2]/'runs'
s=json.loads((H.parent/'command-to-landmark/independent/design.json').read_text())
olds=s['clips']; seeds=list(range(631204001,631204031))
for p in R.rglob('design.json'):
    if H in p.parents:continue
    try:x=json.loads(p.read_text())
    except ValueError:continue
    if isinstance(x,dict):assert set(seeds).isdisjoint(v.get('seed') for v in x.get('clips',[]) if isinstance(v,dict))
cases=[]
for i,seed in enumerate(seeds):
    j=i%6;rep=i//6;surf=('flat','wave','uneven')[j//2];sign=(-1)**j
    donor=olds[3*((i*7)%36)]
    rg=np.random.default_rng(seed);mag=rg.uniform(.50,.94);yaw=round(sign*mag,3);vx=round(rg.uniform(.34,.45),3)
    b=round(1.48+.02*((2*rep+j)%13),2);width=.48
    pos={k:round(rg.uniform(-v,v),6) for k,v in (('x',.23),('y',.23),('yaw',.19))}
    family=f'early-motor-{i+1:02}';way=[[-2,0,0,0],[.32,0,0,0],[.72,.8*vx,0,0],[.82,vx,0,yaw],[b+.58,vx,0,yaw],[b+.93,vx,0,0],[b+1.43,0,0,0],[5.,0,0,0]]
    for label,mul in [('keep',1),('zero',0),('reverse',-1)]:
        cases.append(dict(donor,seed=seed,scene_seed=seed+19508,clip_id=family+'-'+label,family=family,branch=label,
              surface=surf,initial_pose=pos,command_waypoints=way,prefix_yaw_rad_s=yaw,split='preview-motor-confirm',
              packet=dict(plan_id=0,issued_sim_s=round(b-.060,3),apply_sim_s=b,end_sim_s=round(b+width,3),yaw_rad_s=mul*yaw)))
s.update(clips=cases,families=sorted({x['family'] for x in cases}));s.pop('order',None);s.pop('repeat',None)
p=H/'confirmation/design.json';v=json.dumps(s,indent=1)+'\n';assert not p.exists() or p.read_text()==v;p.write_text(v)
