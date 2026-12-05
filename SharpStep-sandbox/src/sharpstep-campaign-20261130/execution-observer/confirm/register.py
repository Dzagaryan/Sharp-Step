from pathlib import Path
import json
import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
spec = json.loads((BASE/'twist-transfer/design.json').read_text())
families,clips = [],[]
for i in range(48):
    seed = 99781501+i
    rng = np.random.default_rng(seed)
    wide = i%2 == 1
    if wide:
        start = np.round([rng.uniform(.16,.59),rng.uniform(-.13,.13),rng.uniform(-.35,.35)],5)
        amp = np.round([rng.uniform(.12,.29),rng.uniform(.10,.24),rng.uniform(.29,.70)],5)
    else:
        start = np.round([rng.uniform(.25,.4),rng.uniform(-.055,.055),rng.uniform(-.23,.23)],5)
        amp = np.round([rng.uniform(.14,.23),rng.uniform(.11,.20),rng.uniform(.37,.60)],5)
    signs = np.array([1 if (i//2//j)%2 else -1 for j in (1,2,4)])
    t = round(1.30+.02*((i*13)%24),2)
    g = dict(family=f'arbiter-{i+1:02}',seed=seed,scene_seed=seed+1000000,apply=t,baseline=start.tolist(),
             surface=('flat','wave','uneven')[(i//2)%3],split='shifted' if wide else 'nominal')
    families.append(g)
    cmd = (start+amp*signs).round(5)
    packet = dict(plan_id=i,issued_sim_s=round(t-(.04,.06,.08)[(i//2)%3],2),apply_sim_s=t,end_sim_s=round(t+.30,2),
                  forward_m_s=cmd[0],left_m_s=cmd[1],yaw_rad_s=cmd[2])
    pose = {k:round(rng.uniform(-v,v),5) for k,v in (('x',.17),('y',.17),('yaw',.16))}
    for branch in ('mixed','cancel','delayed','half'):
        clips.append(dict(g,clip_id=g['family']+'-'+branch,branch=branch,profile='body-twist',initial_pose=pose,
                          heading_target=None,command_waypoints=[[-2,0,0,0],[.2,0,0,0],[.75,*start],[2.45,*start],[3.,*start]],packet=packet))
seeds = {g['seed'] for g in families}
for f in BASE.parent.rglob('design.json'):
    if HERE in f.parents:
        continue
    try:
        other = json.loads(f.read_text())
    except (ValueError,UnicodeError):
        continue
    if isinstance(other,dict):
        assert seeds.isdisjoint(v.get('seed') for v in other.get('clips',[]) if isinstance(v,dict)),f
spec.update(clips=clips,families=families,order=np.random.default_rng(86498).permutation([r['clip_id'] for r in clips]).tolist(),
            repeats=[clips[2]['clip_id'],clips[-1]['clip_id']])
dst = HERE/'design.json'
body = json.dumps(spec,indent=1)+'\n'
assert not dst.exists() or dst.read_text()==body
dst.write_text(body)
