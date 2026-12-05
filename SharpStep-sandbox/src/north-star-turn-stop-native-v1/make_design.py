"""Freeze twelve new seeds, yaw requests, one jittered optical phase per stratum and all 108 assignments."""
from pathlib import Path
import json,random
ROOT=Path(__file__).resolve().parent
d=json.loads((ROOT.parent/'north-star-visual-stop-dev-v1/design.json').read_text())
rng=random.Random(83429107);bins=list(range(12));rng.shuffle(bins)
clips=[];order=[];yaw={'positive':.85,'negative':-.85,'hold':0.};arms=('S2','S8','C')
for i,k in enumerate(bins,1):
    seed=rng.randrange(123800000,123900000);scene_seed=rng.randrange(125800000,125900000)
    frac=(k+rng.random())/12;offset=(frac-.5)/30
    spec=dict(d['clips'][0],clip_id=f'turnstop-{i:02d}',seed=seed,scene_seed=scene_seed,split='prospective-native-turn-stop',
        phase_stratum=k,phase_fraction=frac,phase_offset_s=offset,signal_s=36.5/30+offset,
        initial_pose=dict(x=rng.uniform(-1.65,-1.30),y=rng.uniform(-.030,.030),yaw=rng.uniform(-.025,.025)),
        trajectory_group_id=f'turnstop-{i:02d}',profile='Forward walk 0.68 m/s, exogenous signed yaw step; latch both translational and angular requests to zero only upon completed RGB STOP.')
    clips.append(spec);order.extend([spec['clip_id'],branch,arm] for branch in yaw for arm in arms)
assert len({s['seed'] for s in clips})==len({s['scene_seed'] for s in clips})==len(set(bins))==12
rng.shuffle(order)
d.update(clips=clips,order=order,arms=list(arms),branches=yaw,case_pattern='cases/{clip_id}-{branch}-{arm}',frames=102,registered_index=36,
     diversity_seed=83429107,issued_s=1.14,apply_s=1.20,end_s=1.80,lock_s=1.195,forward_axis_w=[1,0,0],
     duration_s=3.4,horizon_s=1.4)
d.pop('doses_ms')
(ROOT/'design.json').write_text(json.dumps(d,indent=2)+'\n')
