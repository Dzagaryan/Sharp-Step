"""Diagnostic matched-prefix subset, absent any new simulation or controller search."""
from setup import D,read,write
from collections import defaultdict
import csv,sys,numpy as np

def assess(split):
    d=D/split
    spec=read(d/'design.json');score={(r['clip'],r['arm']):float(r['error']) for r in csv.DictReader((d/'routes.csv').open())}
    ticks=list(csv.DictReader((d/'ticks.csv').open()));out={}
    for base,new in [('mpc','plan'),('feed','feedplan')]:
        sub=[];phases=defaultdict(list)
        for c in spec['clips']:
            src=d/'runs'/c['clip_id'];cut=c['packet']['issue'];arr=[];actions=[]
            for m in (base,new):
                st=read(src/m/'vision'/'audit.json')
                actions.append({round(v['t']*50):v['u'] for v in st['writes']})
                with np.load(src/m/'vision'/'observations.npz') as z:
                    pre=z['clocks']<cut-1e-10
                    cam=[i['id'] for i in st['images'] if i['center']+.01<=cut-1e-10]
                    cmd=[(v['u'],v['frame']) for v in st['writes'] if v['t']<cut-1e-10]
                    arr.append([z['position'][pre],z['orientation'][pre],z['gyro'][pre],z['rgb'][cam],np.array(cmd)])
            eq=all(np.array_equal(a,b) for a,b in zip(*arr))
            on=c['packet']['start'];sign=np.sign(c['packet']['vy']);ep=[k for k in actions[0] if cut+1e-10<k/50<on-1e-10];
            kicked=[k for k in ep if abs(actions[1][k]-actions[0][k])>1e-7]
            sub.append(dict(clip=c['clip_id'],family=c['family'],equal=bool(eq),delta=score[c['clip_id'],base]-score[c['clip_id'],new],
                            anticipatory_change=bool(kicked),first_change_ms=(on-min(kicked)/50)*1000 if kicked else None,
                            early_corrective_yaw=float(np.mean([-sign*(actions[1][k]-actions[0][k]) for k in ep]))))
            for ph,lo,hi in [('pre',-.13,0),('moving',0,.48),('after',.48,.75)]:
                phase={}
                for m in [base,new]:
                    ss=[float(r['err']) for r in ticks if r['clip']==c['clip_id'] and r['arm']==m and lo-1e-9<=float(r['t'])-c['packet']['start']<hi-1e-9]
                    phase[m]=np.mean(ss)
                phases[ph].append(phase[base]-phase[new])
        families=set(v['family'] for v in sub)-set(v['family'] for v in sub if not v['equal'])
        out[new]=dict(routes=sub,equal_clips=sum(v['equal'] for v in sub),equal_families=len(families),equal_clip_mean=float(np.mean([v['delta'] for v in sub if v['equal']])),
                      equal_family_mean=float(np.mean([v['delta'] for v in sub if v['family'] in families])),all_phase_delta={p:np.mean(v) for p,v in phases.items()})
    write(d/'prefix_sensitivity.json',out)
if __name__=='__main__':assess(sys.argv[1])
