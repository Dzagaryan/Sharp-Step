from pathlib import Path
import json,hashlib
from collections import defaultdict
import numpy as np
R=Path(__file__).resolve().parent;S=R.parent
read=lambda path:json.loads(path.read_text())
def dump(name,x):(R/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=read(S/'go2-gs-corpus-v1/design.json');co=read(S/'go2-gs-controls-v1/motion/control-05-design.json')['clips'][0]
groups=defaultdict(list);audit=[];all_w=[]
for c in old['clips']:
    if c['split']!='train':continue
    fn=S/'north-star-original-motion-range-v1/scores'/('corpus-'+c['clip_id']+'.json')
    score=read(fn);assert score['split']=='train';ws=score['data']['20']['windows'];all_w.extend(ws)
    for k in (c['surface'],c['profile'],c['surface']+'/'+c['profile']):groups[k].extend(ws)
    audit.append(dict(clip=c['clip_id'],file=str(fn.relative_to(S)),digest=sha(fn)))
thr=float(np.quantile([w['ray'] for w in all_w],.75))
assert len(audit)==40 and len(all_w)==480 and abs(thr-1.9910740651307515)<1e-10
dump('train-only.json',dict(clips=audit,train_windows=len(all_w),threshold=thr,groups={k:dict(n=len(ws),high=sum(w['ray']>=thr for w in ws),high_with_tracks=sum(w['ray']>=thr and w['support']>0 for w in ws),mean_ray=float(np.mean([w['ray'] for w in ws]))) for k,ws in groups.items()}))
jobs=(('flat','straight-control'),('wave','straight-wave'),('flat','accelerate-turn-stop'),('uneven','turn'))
seeds=np.random.default_rng(71384628).choice(np.arange(820001,900001),size=4,replace=False)
clips=[]
for i,((surface,profile),seed) in enumerate(zip(jobs,seeds,strict=True)):
    seed=int(seed);g=np.random.default_rng(seed)
    # Exact sampling order used by the published corpus generator.
    speed=round(g.uniform(.32,.49),4);slow=round(g.uniform(.18,.30),4);yaw=round(g.choice([-1,1])*g.uniform(.22,.50),4);shift=round(g.uniform(1,1.5),2)
    initial={k:round(float(g.uniform(-rad,rad)),5) for k,rad in [('x',.3),('y',.3),('yaw',.2)]}
    if i<2:wp=[[-2,.4,0,0],[5,.4,0,0]]
    elif i==2:wp=co['command_waypoints']+[[5.,0,0,0]]
    else:wp=[[-2,speed,0,0],[shift,speed,0,0],[shift+.3,speed,0,yaw],[3.8,speed,0,yaw],[4.15,speed,0,0],[5,speed,0,0]]
    clips.append(dict(clip_id=f'bridge-{i+1:02}',seed=seed,scene_seed=seed+1000000,profile=profile,surface=surface,initial_pose=initial,
         command_waypoints=wp,heading_target=co['heading_target'] if i==2 else None,split='fresh-development'))
d={k:old[k] for k in ('duration_s','warmup_s','sample_hz','control_hz','observer_transport_ms','camera_offset_m','fps','width','height')}
d.update(clips=clips,exposures_ms=[8,20],subframes=48,light_electrons_per_white_8ms=1000,train_q75_px192=thr)
dump('design.json',d)
