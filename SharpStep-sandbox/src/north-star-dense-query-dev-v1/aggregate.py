from pathlib import Path
import json,sys,hashlib
import numpy as np
H=Path(__file__).resolve().parent
def rd(p):return json.loads(p.read_text())
def wr(p,o):p.write_text(json.dumps(o,sort_keys=True,indent=1,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def aggregate(phase):
    sums={}
    for arm in ['ready-affine','ready-lk']:
        rows={p.name.split('-ready-')[0]:rd(p) for p in sorted((H/'scores'/phase).glob('*-'+arm+'.json'))}
        assert len(rows)==(4 if phase=='A' else 6)
        r=list(rows.values())
        d={'routes':rows}
        for method in ['B','D']:
            d[method]=dict(qualified=sum(x['geometry'][method]['qualified'] for x in r),
                        delta_max_yaw=max(x['geometry'][method]['delta_yaw_pitch'][0] for x in r),
                        delta_max_pitch=max(x['geometry'][method]['delta_yaw_pitch'][1] for x in r))
            for task in ['own','B','nominal']:
                d[method][task]={}
                for tag in ['center','act','central_ray_only']:
                    v=[x['choices'][method][task][tag] for x in r]
                    d[method][task][tag]=dict(correct=sum(x['correct'] for x in v),visible=sum(x['visible'] for x in v),
                         penalty=float(np.mean([x['penalty'] for x in v])),reliable=sum(x['correct']>=57 for x in v),
                         mean_prefix=float(np.mean([x['prefix'] for x in v])))
        sums[arm]=d
    return sums
def main(phase):
    sums=aggregate(phase);wr(H/f'phase-{phase}.json',sums)
    a=sums['ready-affine'];old,new=a['B'],a['D']
    oa,na=[m['own']['act'] for m in [old,new]]
    if phase=='A':
        guards=dict(support=new['qualified']>=old['qualified'],own_count=na['correct']>=oa['correct']-2,
                   own_penalty=na['penalty']<=oa['penalty']+.05,original_count=new['B']['act']['correct']>=old['B']['act']['correct']-2)
        wr(H/'development.json',dict(passed=all(guards.values()),guards=guards,operator=sha(H/'selector.py')))
    else:
        guards=dict(support=new['qualified']==6,own_count=na['correct']>=oa['correct']+12,own_penalty=na['penalty']<oa['penalty'],
                   reliable=na['reliable']>=oa['reliable'],original_count=new['B']['act']['correct']>=old['B']['act']['correct']-2,
                   angles=new['delta_max_yaw']<=1 and new['delta_max_pitch']<=4)
        dev=rd(H/'development.json')
        wr(H/'deploy.json',dict(approved=dev['passed'] and all(guards.values()),A=dev['guards'],B=guards,selector_sha256=sha(H/'selector.py'),
              held_out_state_scores=sha(H/'phase-B.json'),endpoint='own selected static patch; separate old named B and nominal ray'))
    print(phase,'own',oa['correct'],na['correct'],'initial',old['qualified'],new['qualified'],'same target',old['B']['act']['correct'],new['B']['act']['correct'])
if __name__=='__main__':main(sys.argv[1])
