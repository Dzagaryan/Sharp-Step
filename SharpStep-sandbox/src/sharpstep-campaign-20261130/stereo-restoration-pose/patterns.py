"""Contribution of estimates, pose failures, and held worlds to paired endpoint differences."""
from collections import Counter
from pathlib import Path
import json

import numpy as np

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())

def run(phase):
    q=read(HERE/(phase+'-results.json'))
    locations=sorted((HERE/'records'/phase).glob('*/complete.json'))
    methods={50:'20-motion',200:'20-motion',1000:'12-motion'}
    out={}
    for l,model in methods.items():
        rr={}
        for policy in ('own','fixed'):
            rows={}
            for metric,key,cap in [('rotation_deg','orientation_deg',15.),('translation_mm','translation_mm',250.)]:
                winner=q[str(l)][policy]['comparisons']['strongest_classical'][metric]['control']
                parts={};total=2*len(locations);signs=[];init={model:[],winner:[]}
                for f in locations:
                    win=read(f)['windows'];route=0.
                    for s in (38,98):
                        if s not in win:parts.setdefault('no_frames',[]).append(0.);continue
                        bank=read(f.parent/f'{s}-{l}.json')['methods']
                        a,b=bank[model][policy],bank[winner][policy]
                        group=('both' if a['ok'] and b['ok'] else 'candidate_only' if a['ok'] else 'classical_only' if b['ok'] else 'neither')
                        v=(min(cap,b[key]) if b['ok'] else cap)-(min(cap,a[key]) if a['ok'] else cap)
                        route+=v/2
                        parts.setdefault(group,[]).append(v)
                        for m,vv in [(model,a),(winner,b)]:init[m].append((vv['initial'],vv['tracks'],vv['inliers']))
                    signs.append((route,f.parent.name))
                result={k:dict(count=len(x),contribution=float(np.sum(x)/total)) for k,x in parts.items()}
                value=q[str(l)][policy]['comparisons']['strongest_classical'][metric]['gain']
                assert abs(sum(v['contribution'] for v in result.values())-value)<1e-7
                rows[metric]=dict(control=winner,components=result,landmark_medians={k:np.median(x,axis=0).tolist() for k,x in init.items()},
                                    largest_positive=sorted(signs,reverse=True)[:3],largest_negative=sorted(signs)[:3])
            rr[policy]=rows
        out[l]=rr
    (HERE/(phase+'-patterns.json')).write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':
    import sys
    run(sys.argv[1])
