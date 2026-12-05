from pathlib import Path
import numpy as np,json
D=Path(__file__).resolve().parent
RUNS=next(p for p in D.parents if p.name=='runs')
old=json.loads((RUNS/'sharpstep-campaign-20261130/command-to-landmark/independent/design.json').read_text())
seeds=list(range(99319401,99319425));clips=[];fams=[]
for f in RUNS.rglob('design.json'):
    if D in f.parents:continue
    try:a=json.loads(f.read_text())
    except (ValueError,UnicodeError):continue
    if isinstance(a,dict):assert set(seeds).isdisjoint(z.get('seed') for z in a.get('clips',[]) if isinstance(z,dict))
# Deterministic cycling through old family strata; equal flat/ramp/rough totals.
prior=old['families'];surfs=sorted({x['surface'] for x in prior})
for i,seed in enumerate(seeds):
    sf=surfs[i%3];pool=[p for p in prior if p['surface']==sf];don=pool[(i//3)%len(pool)]
    g=np.random.default_rng(seed);fam=f'mount-fork-{i+1:02}';proto=next(v for v in old['clips'] if v['family']==don['family'])
    yaw=round((-1)**i*g.uniform(.52,.96),3);vx=round(g.uniform(.34,.45),3)
    pos={k:round(g.uniform(-mx,mx),6) for k,mx in [('x',.25),('y',.25),('yaw',.20)]}
    way=[[s,round(x/proto['command_waypoints'][4][1]*vx,4) if x else 0.,y,round(a/proto['prefix_yaw_rad_s']*yaw,3) if a else 0.] for s,x,y,a in proto['command_waypoints']]
    for br,sg in [('keep',1),('zero',0),('reverse',-1)]:
        clips.append(dict(proto,clip_id=fam+'-'+br,family=fam,branch=br,seed=seed,scene_seed=seed+2000000,
            initial_pose=pos,command_waypoints=way,prefix_yaw_rad_s=yaw,packet=dict(proto['packet'],yaw_rad_s=round(sg*yaw,3)),split='fresh-target-mount'))
    fams.append(dict(family=fam,surface=sf,seed=seed,example=don['family']))
old.update(clips=clips,families=fams,master_seed=904150,order=np.random.default_rng(904150).permutation([r['clip_id'] for r in clips]).tolist(),repeat=clips[0]['clip_id'])
print({s:sum(1 for c in fams if c['surface']==s) for s in surfs})
dst=D/'design.json';raw=json.dumps(old,indent=1)+'\n';assert not dst.exists() or dst.read_text()==raw;dst.write_text(raw)
