"""Exact rational optical and 50-Hz availability times without reading a physical run."""
from pathlib import Path
from fractions import Fraction as Q
import math,json
R=Path(__file__).resolve().parent
TRIAL=R.parent/'north-star-mixed-material-phase-confirm-v1'
OLD=R.parent/'north-star-mixed-material-native-dev-v1'
read=lambda p:json.loads(p.read_text())
def c(i):return Q(100*i+50,3)
def samples(i):return [c(i)-4+Q(2*j+1,6) for j in range(24)]
def ctick(t,hz):return Q(1000,hz)*math.ceil(t*hz/1000)
def first(t,n):
    return next(i for i in range(-2,6) if sum(s>=t for s in samples(i))>=n)
def ready(i,mode):
    return c(i)+4 if mode=='optical' else ctick(samples(i)[-1],200)
def delay(p,q,delta,mode):
    return ctick(ready(q,mode)+delta,50)-ctick(ready(p,mode)+delta,50)
def analysis(ticks,mode):
    paired=[(first(5*k,1),first(5*k,24)) for k in ticks]
    cuts=sorted({Q(0),Q(20)}|{(-ready(i,mode))%20 for pair in paired for i in pair})
    def row(d):
        v=[delay(a,b,d,mode) for a,b in paired]
        return dict(avg=sum(v,Q(0))/len(v),v=v)
    intervals=[];ensemble=Q(0);atoms=[]
    for a,b in zip(cuts,cuts[1:]):
        mid=(a+b)/2;rec=row(mid)
        intervals.append(dict(start=float(a),end=float(b),n20=rec['v'].count(20),n40=rec['v'].count(40),mean_ms=float(rec['avg'])))
        ensemble+=rec['avg']*(b-a)/20
        z=row(a);atoms.append(dict(delta=float(a),mean_ms=float(z['avg']),n20=z['v'].count(20),n40=z['v'].count(40)))
    allmeans=[x['mean_ms'] for x in intervals+atoms];return dict(phase_zero={'per_case':[float(x) for x in row(0)['v']],'mean':float(row(0)['avg'])},
            range_mean=[min(allmeans),max(allmeans)],uniform_offset_mean=float(ensemble),exact_mean=str(ensemble),intervals_open=intervals,boundary_points=atoms)
def main():
    d=read(TRIAL/'design.json');cohort=d['clips'];assert sorted(r['phase_tick'] for r in cohort)==list(range(20))
    assert len(d['assignments'])==80 and d['subframes']==24 and d['fps']==30 and d['control_hz']==50 and d['sample_hz']==200
    grid=[]
    for r in sorted(cohort,key=lambda x:x['phase_tick']):
        k=r['phase_tick'];assert round(r['cue_s']*200)%20==k;t=5*k
        a=first(t,1);b=first(t,24);local_new=[sum(v>=t for v in samples(j)) for j in range(3)]
        grid.append(dict(phase=k,event_ms=t,state=r['clip_id'],counts_in_block=local_new,first_any_frame=a,first_full_frame=b,
                 first_any_new=sum(v>=t for v in samples(a)),first_any_center_ms=float(c(a)),first_full_center_ms=float(c(b)),
                 optical_opportunity_ms=float(c(b)-c(a)),native_available_any_ms=float(ready(a,'native')),native_available_full_ms=float(ready(b,'native')),
                 native_zero_motor_any_ms=float(ctick(ready(a,'native'),50)),native_zero_motor_full_ms=float(ctick(ready(b,'native'),50)),
                 native_zero_gain_ms=float(delay(a,b,0,'native'))))
    ticks=list(range(20));mixed=[x for x in grid if x['first_any_frame']!=x['first_full_frame']]
    A={name:analysis(ticks,name) for name in ('optical','native')}
    raw_gain=sum((c(first(5*k,24))-c(first(5*k,1)) for k in ticks),Q(0))/20
    physical_gain=sum((ready(first(5*k,24),'native')-ready(first(5*k,1),'native') for k in ticks),Q(0))/20
    historical=read(OLD/'design.json');om=[r for r in historical['clips'] if r['clip_id'].startswith('mix-native-')]
    past=[round(r['cue_s']*200)%20 for r in om]
    out=dict(phase_table=grid,mixed=[x['phase'] for x in mixed],fraction=len(mixed)/20,
        mean_first_image_gain_ms=float(raw_gain),exact_first_image_mean=str(raw_gain),mean_native_pose_gain_ms=float(physical_gain),exact_native_pose_mean=str(physical_gain),
        max_first_image_gain_ms=float(Q(100,3)),max_motor_gain_ms=max(max(x['phase_zero']['per_case']) for x in A.values()),grid_models=A,
        historic=dict(phases=past,first_any_counts=[sum(u>=5*k for u in samples(first(5*k,1))) for k in past],native_model=analysis(past,'native'),
                        closed_report_observed_mean_ms=15.,closed_report_95_route_interval_ms=[-15.47,45.47]))
    (R/'bound.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
