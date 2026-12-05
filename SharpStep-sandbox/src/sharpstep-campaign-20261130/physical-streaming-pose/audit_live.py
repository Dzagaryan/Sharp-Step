import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from schedule_live import ROOT,OLDRES,write,windows,OLD,ride_info
from modules import geo
def analyze():
    d,_,cal,_,_=ride_info('holdout')
    v=json.loads((ROOT/'design.json').read_text());lines=v['new']
    prior=[(int(ii[0])-11,int(ii[-1])) for _,_,ii in windows('holdout')]
    for path,col in [(OLD/'physical-pose-rescue/design.json','left_ids'),(ROOT.parent/'physical-target-at-time/design.json','left')]:
        prior.extend((w[col][0],w[col][-1]) for w in json.loads(path.read_text())['holdout']['windows'])
    prior.extend((w['ids'][0]-11,w['ids'][-1]) for w in json.loads((OLDRES/'design.json').read_text())['holdout'])
    current=[(s['j']-11,s['ids'][-1]) for s in lines]
    assert len(prior)==v['prior_ranges'] and len(set(v['native']))==8
    assert all(b<c or d<a for a,b in current for c,d in prior)
    assert all(b<c for (a,b),(c,d) in zip(current,current[1:]))
    alts={}
    for s in lines:
        base=ROOT/'results/prepared'/f"{s['b']}-{s['i']}"
        r={m:json.loads((base/(m+'.json')).read_text()) for m in ['raw','late','light','eager']}
        t=d['left_t'][np.array(s['ids'])[[0,-1]]];ref=geo.integral(d,*t,cal['axes'][0]);poses={'nominal':ref}
        for off in [-.005,.005]:poses[f'time{off}']=geo.integral(d,*(t+off),cal['axes'][0])
        for axis,e in zip('XYZ',np.eye(3)):
            for deg in [-2,2]:
                q=Rotation.from_rotvec(e*np.deg2rad(deg));poses[f'{axis}{deg}']=q*ref*q.inv()
        for source,truth in poses.items():
            grp=alts.setdefault(source,{m:{'error':[],'useful':0} for m in r})
            for mode,rr in r.items():
                est=Rotation.from_rotvec(rr['pose']) if rr['pose'] is not None else Rotation.identity()
                err=float(np.rad2deg((est.inv()*truth).magnitude()));angle=np.rad2deg(truth.magnitude())
                useful=(rr['pose'] is not None and err<=2 and err<angle and (angle<1 or err<np.rad2deg((est*truth).magnitude())))
                grp[mode]['error'].append(err);grp[mode]['useful']+=int(useful)
                if source=='nominal':assert abs(err-rr['err'])<1e-7 and useful==rr['useful']
    for source,grp in alts.items():
        for m,v in grp.items():v['mean_error_deg']=float(np.mean(v.pop('error')))
    write(ROOT/'reference-audit.json',dict(no_overlap_with_ranges=len(prior),new_nonoverlap=len(current),sensitivity=alts))
if __name__=='__main__':analyze()
