import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from common import HERE,meta,write,yaw

ARMS=['hold','visual','gyro']
LABELS=['lidar','direct','center']

def quant(x):
    return None if not len(x) else [float(a) for a in np.quantile(x,[0,.5,.95,1])]

def evaluate(folder):
    f=json.loads((folder/'frontend.json').read_text())
    packets=json.loads((folder/'received.json').read_text())
    ref=json.loads((folder/'labels.json').read_text())
    m=meta(f['tag'])
    frames={x[0]:x for x in f['frames']}
    rows=[]
    candidates=defaultdict(dict)
    for r in packets:
        tick,arm,rev,ident,frame,T,late,x,y,rx,ry,wz=r
        assert T==f['ticks'][tick] and ident==frames[frame][2]
        assert rev not in candidates[(tick,arm)]
        candidates[tick,arm][rev]=r
    arms=sorted(set(r[1] for r in packets))
    for arm in arms:
        for tick,T in enumerate(f['ticks']):
            by=candidates[tick,arm]
            good=[r for k,r in sorted(by.items()) if r[6]<=0]
            for phase,r in [('early',by.get(0)),('update',by.get(1)),('effective',good[-1] if good else None)]:
                base=dict(arm=ARMS[arm],phase=phase,tick=tick,sent=r is not None,ontime=False,
                          group=folder.name,mode=f['mode'],tag=f['tag'])
                rows.append(base)
                if r is None:continue
                _,_,rev,ident,frame,_,late,x,y,rx,ry,wz=r
                base.update(ontime=late<=0,slack=-late*1e-6,age=(T-frames[frame][1])*1e3,
                            revision=rev,frame=frame,id=ident)
                q=ref[f'{frame}/{tick}']
                if 'row_ms' in q:base['clock_offset']=q['row_ms']
                for name in LABELS:
                    if name in q:
                        y0=q[name]
                        e=float(.4*np.linalg.norm(np.array([x,y])-y0))
                        er=float(.4*np.linalg.norm(np.array([rx,ry])-y0))
                        w=float(yaw(y0,m['K'],m['D'])[0])
                        base[name]=[e,abs(wz-w),er]
                if 'lidar' in q and 'direct' in q:
                    base['refs_disagreement']=float(.4*np.linalg.norm(np.array(q['lidar'])-q['direct']))
    front=dict(frames=len(frames),decoded=len(frames)+len(f['skipped']),assigned=len(f['ticks']),wire_bytes=f['wire_bytes'],
               selected=len(set(x[2] for x in frames.values() if x[2]>=0)),
               metrics={k:[x[i] for x in frames.values()] for k,i in [('n',5),('decode_ms',6),('preprocess_ms',7),('tracking_ms',8),('source_ready_ms',9)]},
               age_at_recv=[(x[10]-x[1])*1e3 for x in frames.values()],work_ms=[x[4] for x in f['work'] if x[4] is not None],
               wake_ms=[x[3] for x in f['work']],sensor_age=[x[5] for x in f['work'] if len(x)>5 and x[5] is not None],
               skipped_decode=[x[1] for x in f['skipped']])
    return rows,front

def aggregate(rows):
    sent=[x for x in rows if x['sent']]
    done=[x for x in sent if x['ontime']]
    out=dict(assigned=len(rows),sent=len(sent),ontime=len(done),
        packet_slack_ms=quant([x['slack'] for x in sent]),image_age_ms=quant([x['age'] for x in done]),
        effective_early=sum(x['revision']==0 for x in done),effective_update=sum(x['revision']==1 for x in done),
        ref_disagreement=quant([x['refs_disagreement'] for x in done if 'refs_disagreement' in x]),
        row_offset_ms=quant([x['clock_offset'] for x in done if 'clock_offset' in x]))
    for key in LABELS:
        z=[x for x in done if key in x]
        e=[x[key][0] for x in z]
        groups=set(x['group'] for x in z)
        out[key]=dict(with_reference_sent=sum(key in x for x in sent),with_reference_ontime=len(z),
                  chunks_with_truth=len(groups),chunks_with_useful_1=len(set(x['group'] for x in z if x[key][0]<=1)),
                  source_frames=len(set((x['group'],x['frame']) for x in z)),
                  timely_1=sum(v<=1 for v in e),timely_2=sum(v<=2 for v in e),
                  mean=float(np.mean(e)) if e else None,error_px192=quant(e),
                  row_error_px192=quant([x[key][2] for x in z]),yaw_abs_rad_s=quant([x[key][1] for x in z]))
    return out

def summary(kind):
    allrows=[];front={};summary={}
    dirs=sorted((HERE/kind).glob('*/labels.json'))
    for p in dirs:
        data,fe=evaluate(p.parent)
        allrows.extend(data)
        mode=data[0]['mode'];arm=data[0]['arm']
        front[p.parent.name]=fe
    for mode in sorted(set(x['mode'] for x in allrows)):
        sub=[x for x in allrows if x['mode']==mode]
        core={};stat=defaultdict(list);counts=defaultdict(int)
        for name,fe in front.items():
            if not any(x['group']==name for x in sub):continue
            for k in ['frames','decoded','assigned','selected']:counts[k]+=fe[k]
            for k,val in fe['metrics'].items():stat[k].extend(val)
            for k in ['age_at_recv','work_ms','wake_ms','sensor_age','skipped_decode']:stat[k].extend(fe[k])
        for arm in ARMS:
            armrows=[x for x in sub if x['arm']==arm]
            core[arm]={phase:aggregate([x for x in armrows if x['phase']==phase]) for phase in ['early','update','effective']}
        per_chunk={}
        for g in sorted(set(x['group'] for x in sub)):
            z=[x for x in sub if x['group']==g and x['phase']=='effective']
            per_chunk[g]={k:aggregate([x for x in z if x['arm']==k]) for k in ARMS if any(x['arm']==k for x in z)}
        # Match exactly the same physical ID, source JPEG and time among the three delivered commands.
        filt=defaultdict(dict)
        for x in sub:
            if x['phase']=='effective' and x['ontime']:
                filt[x['group'],x['tick'],x['frame'],x['id']][x['arm']]=x
        matched={}
        for label in LABELS:
            keep=[v for v in filt.values() if len(v)==3 and all(label in a for a in v.values())]
            matched[label]=dict(n=len(keep),p95={k:quant([v[k][label][0] for v in keep]) for k in ARMS},
                                one={k:sum(v[k][label][0]<=1 for v in keep) for k in ARMS})
        summary[mode]=dict(front_counts=counts,front={k:quant(v) for k,v in stat.items()},policy=core,
                           matched=matched,chunks=per_chunk)
    write(HERE/(kind+'-summary.json'),summary)
    return summary

if __name__=='__main__':
    import sys
    a=summary(sys.argv[1])
    for m,v in a.items():
        print(m,v['front_counts'],v['front']['source_ready_ms'])
        for k,p in v['policy'].items():
            z=p['effective']
            print(k,z['assigned'],z['ontime'],'early',p['early']['ontime'],'update',p['update']['ontime'],
                  [(i,z[i]['with_reference_ontime'],z[i]['timely_1'],z[i]['error_px192'],z[i]['chunks_with_truth']) for i in LABELS])
