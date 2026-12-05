"""Prespecified family-paired uncertainty and deadline-aware comparisons of the cheap ISP."""
import json,csv,sys
from collections import defaultdict
import numpy as np
from layout import *
def val(v):return float(v) if np.isfinite(v) else None
def quant(a,p):return np.sort(a)[int(np.ceil(len(a)*p))-1]
def main():
    archive=[json.loads(p.read_text()) for p in (D/'outcomes').glob('*/*.json')]
    assert len(archive)==528,len(archive)
    by=defaultdict(list);cross=defaultdict(list)
    for z in archive:
        k,st,l,ms,adc,m=z['job'];assert k in CASES and adc==2
        by[l,m,k].append(z);cross[k,st,l].append(z)
        assert all(r['feature_recv'] is None or r['feature_recv']<=r['nominal'] for r in z['motor'])
        assert all(not r['fresh'] or r['ideal_age']<=1000/30+.00001 for r in z['frames'])
    for grp in cross.values():
        assert len(grp)==4 and len({str(z['point']) for z in grp})==1
        assert len({tuple(v['crc'] for v in z['stamps']) for z in grp})==1
    cols=['own_rgb','used_rgb','epe','used_epe','ret','used_ret','fresh','fresh_correct','visible','track_ok','never','mean_epe','mean_used_epe']
    table=[];familytable=[];effects={};groups={};gates={};phase={}
    sample=np.random.default_rng(625813).integers(len(CASES),size=(12000,len(CASES)))
    for l,ms in LEVELS:
        ages={};allsets={};modes=['bilinear','mhc','wiener','reg5edge']
        for m in modes:
            rr=[];age=[];rgb=[];coord=[];jitter=[];wire=[]
            for k in CASES:
                parts=sorted(by[l,m,k],key=lambda z:z['job'][1]);assert len(parts)==2
                rows=[];times=[]
                for z in parts:
                    f=z['frames'];logs=z['logs'];motor=z['motor']
                    times += [np.inf if r['age'] is None else r['age'] for r in f]
                    rgb += [(r['rgb']-r['read'])*1e-6 for r in logs]
                    coord += [(r['feature']-r['read'])*1e-6 for r in logs]
                    jitter += [(r['recv']-r['nominal'])*1e-6 for r in motor]
                    wire += [(r['recv']-r['wrote'])*1e-6 for r in motor]
                    rows.append([np.mean([r['own_db'] for r in f]),np.mean([r['buf_db'] for r in f]),f[-1]['own_epe'],f[-1]['buf_epe'],
                        all(r['own_ret'] for r in f),all(r['buf_ret'] for r in f),np.mean([r['fresh'] for r in f]),np.mean([r['fresh'] and r['own_ret'] for r in f]),
                        np.mean([r['visible'] for r in f]),np.mean([r['ok'] for r in logs]),np.mean([r['age'] is None for r in f]),
                        np.mean([r['own_epe'] for r in f]),np.mean([r['buf_epe'] for r in f])])
                mu=np.mean(rows,axis=0);rr.append(mu);age.append(times);familytable.append(dict(light=l,mode=m,family=k,**dict(zip(cols,mu))))
            a=np.array(rr);allsets[m]=a;ages[m]=np.asarray(age)
            r=dict(light=l,mode=m,frames=len(rgb),**dict(zip(cols,a.mean(0))))
            for lab,vec in [('age',np.ravel(age)),('isp',rgb),('coord',coord),('joint_stamp',jitter),('wire',wire)]:
                for p in (.50,.95,.99):r[f'{lab}_p{int(100*p)}']=val(quant(vec,p))
            r['fresh_count']=round(r['fresh']*len(rgb));r['fresh_eligible']=bool(r['age_p95'] is not None and r['age_p95']<=1000/30 and r['fresh']>=.95)
            table.append(r)
        actual={r['mode']:r for r in table if r['light']==l}
        c=actual['reg5edge'];fx={};cg={}
        eligible=[m for m in modes[:-1] if actual[m]['fresh_eligible']]
        groups[l]=dict(best_eligible_rgb=max(eligible,key=lambda m:actual[m]['own_rgb']) if eligible else None,
            best_eligible_epe=min(eligible,key=lambda m:actual[m]['epe']) if eligible else None,
            best_eligible_used_epe=min(eligible,key=lambda m:actual[m]['used_epe']) if eligible else None,eligible=eligible)
        for ref in modes[:-1]:
            b=actual[ref];x=allsets['reg5edge']-allsets[ref];x[:,[2,3,11,12]]*=-1
            q=np.quantile(x[sample].mean(1),[.025,.975],axis=0)
            s={n:dict(point=float(v),lo=float(lo),hi=float(hi)) for n,v,lo,hi in zip(cols,x.mean(0),*q)}
            d=None if c['age_p95'] is None or b['age_p95'] is None else c['age_p95']-b['age_p95']
            bs=[]
            for si in np.array_split(sample,40):
                N=si.shape[1]*ages[ref].shape[1];ix=int(np.ceil(.95*N))-1
                rq=np.partition(ages[ref][si].reshape(len(si),N),ix,axis=1)[:,ix]
                cq=np.partition(ages['reg5edge'][si].reshape(len(si),N),ix,axis=1)[:,ix]
                with np.errstate(invalid='ignore'):bs.extend(cq-rq)
            bq=np.asarray(bs);finite=bq[np.isfinite(bq)]
            s['latency_overhead_ms']=dict(point=d,lo_finite=val(np.quantile(finite,.025)) if len(finite) else None,
               hi_finite=val(np.quantile(finite,.975)) if len(finite) else None,bootstrap_finite=float(len(finite)/len(bq)))
            timely=bool(c['fresh_eligible'] and d is not None and d<=1.0 and s['fresh']['point']>=-.02)
            g=timely and s['epe']['point']>=.020 and s['used_epe']['point']>=.020 and s['ret']['point']>=0 and s['own_rgb']['point']>=-.10
            qg=timely and s['own_rgb']['point']>=.20 and s['used_rgb']['point']>=.20 and s['epe']['point']>=-.020 and s['used_epe']['point']>=-.020 and s['ret']['point']>=-.05
            cg[ref]=dict(equal_wait=timely,geometry=bool(g),quality=bool(qg),faster_5ms=bool(d is not None and d<=-5))
            fx[ref]=s
        effects[l]=fx;gates[l]=cg
        theoretical=23.3333333333 if l==1000 else 30.
        phase[l]=dict(floor_ms=theoretical,mhc_empirical=actual['mhc']['age_p95'],maximum_gain_vs_mhc=None if actual['mhc']['age_p95'] is None else actual['mhc']['age_p95']-theoretical)
    motor=sum(len(z['motor']) for z in archive);moved=sum(v['delta_native_rms_rad']>1e-6 for z in archive for v in z['motor'])
    for path,rows in [('test-table.csv',table),('test-families.csv',familytable)]:
        with (D/path).open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    out=dict(assignments=len(archive),images=sum(len(z['frames']) for z in archive),motor=motor,changed_motor=moved,groups=table,
        test_eligible_best=groups,effects=effects,gates=gates,phase=phase)
    (D/'test-results.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':main()
