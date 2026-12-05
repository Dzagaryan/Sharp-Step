"""Evaluate complete TRAIN first and open only the pre-existing ten VAL routes once."""
import json
import sys
import time
import os
import numpy as np
from scipy.stats import t
import torch
from specialist import HERE,STUDY,CUTOFF,load,restore,enhance,load_adapter,strength
from shared import AREA,IDS,read,save,digest,record,field,routes

def summary(rows):
    names=list(rows[0]['mse'])
    result={}
    ids=sorted({r['route'] for r in rows})
    db=lambda mse:10*np.log10(65025/mse)
    for name in names:
        group={}
        for key,sub in [('all',rows),('strong',[r for r in rows if r['strong']]),('lower',[r for r in rows if not r['strong']])]:
            per=[]
            for route in ids:
                v=[r['mse'][name] for r in sub if r['route']==route]
                if v:per.append((route,np.mean(db(np.asarray(v))),db(np.mean(v))))
            group[key]=dict(n_frames=len(sub),n_routes=len(per),mse=float(np.mean([r['mse'][name] for r in sub])),
                frame_weighted_psnr=float(np.mean([db(r['mse'][name]) for r in sub])),
                route_mean_psnr=float(np.mean([v[1] for v in per])),route_pooled_psnr=float(np.mean([v[2] for v in per])),
                route={k:[float(a),float(b)] for k,a,b in per})
        result[name]=group
    def ci(vals):
        a=np.array(vals)
        half=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
        return [float(a.mean()-half),float(a.mean()+half)]
    dif={}
    for ref in ('inverse','teacher','shuffled','continued','first_blind','old_rgb'):
        if ref not in result:continue
        dif[ref]={}
        for k in ('all','strong','lower'):
            local=result['correct'][k]
            ctrl=result[ref][k]
            dd=np.asarray([np.asarray(x)-ctrl['route'][i] for i,x in local['route'].items()])
            dif[ref][k]=dict(mse_ratio=float(local['mse']/ctrl['mse']),route_mean_delta=float(dd[:,0].mean()),
                             route_mean_ci95=ci(dd[:,0]),route_pooled_delta=float(dd[:,1].mean()),route_pooled_ci95=ci(dd[:,1]))
    # Cluster-resample routes for heavy-pixel SSE ratio. Each selected whole route contributes its observed heavy count.
    sums=np.array([[sum(r['mse'][m] for r in rows if r['strong'] and r['route']==key)
                    for m in ('correct','inverse','teacher','shuffled','continued')] for key in ids])
    draws=np.random.default_rng(215700).integers(len(ids),size=(7000,len(ids)))
    boot=sums[draws].sum(axis=1)
    heavy_ci={name:np.quantile(boot[:,0]/boot[:,i],[.025,.975]).tolist()
              for i,name in enumerate(('correct','inverse','teacher','shuffled','continued')) if i}
    return dict(methods=result,correct_minus=dif,heavy_mse_ratio_route_bootstrap95=heavy_ci)

def bench(split):
    if split=='validation':
        assert (HERE/'train-evaluation.json').is_file()
    base=load(STUDY/'models/71103-gyro.pt');continued=load(HERE/'models/continued.pt')
    nets={k:load_adapter(k) for k in ('correct','shuffled')}
    entries=[];mismatch=0
    for key in routes(split):
        with np.load(AREA/'frames'/f'{key}.npz') as f,np.load(STUDY/'cache'/f'{key}.npz') as c:
            guides=c['gyro'];images=f['noisy'];targets=f['sharp'];teacher=c['teacher'];frames=f['frame_id']
        if split=='validation':old=read(STUDY/'val-frames'/f'{key}.json')
        for i,(g,img,ref,fr) in enumerate(zip(guides,images,targets,frames)):
            strong=strength(g)>=CUTOFF
            prior=restore(base,img,g)
            outs={k:enhance(n,img,prior,g,gate=True) for k,n in nets.items()}
            outs.update(inverse=prior,continued=restore(continued,img,g),teacher=teacher[i])
            if not strong:
                mismatch+=sum(int(not np.array_equal(outs[m],prior)) for m in nets)
            mse={k:float(np.square(v.astype('i4')-ref).mean(dtype='f8')) for k,v in outs.items()}
            if split=='validation':
                assert int(fr)==old[i]['frame']
                np.testing.assert_allclose(mse['inverse'],old[i]['methods']['71103-gyro']['mse'],rtol=0,atol=1e-12)
                np.testing.assert_allclose(mse['teacher'],old[i]['methods']['teacher']['mse'],rtol=0,atol=1e-12)
                mse.update(first_blind=old[i]['methods']['first_blind']['mse'],old_rgb=old[i]['methods']['71103-rgb']['mse'])
            entries.append(dict(route=key,frame=int(fr),strong=strong,strength=strength(g),mse=mse))
    out=summary(entries)
    out.update(split=split,rows=entries,weak_bypass_mismatches=mismatch)
    assert mismatch==0
    save(HERE/f'{split}-evaluation.json',out)
    print(split,'correct',out['correct_minus']['inverse']['strong'],flush=True)

def timing():
    assert (HERE/'validation-evaluation.json').is_file()
    records=[]
    for key in routes('validation'):
        r=record(key)
        with np.load(AREA/'frames'/f'{key}.npz') as f:
            images=f['noisy']
        for j,fr in enumerate(IDS):
            one=dict(r,reference_s=r['reference_s'][j:j+1],gs_ready=r['gs_ready'][j:j+1])
            records.append((key,fr,images[j],one))
    net=load_adapter('correct')
    base=load(STUDY/'models/71103-gyro.pt')
    def call(name,img,rec):
        g=field(rec)[0]
        p=restore(base,img,g)
        return g,enhance(net,img,p,g) if name=='correct' else p
    order=np.random.default_rng(215703)
    for i in (0,17,24,29,34,61,75,89):
        for n in ('inverse','correct'):
            call(n,records[i][2],records[i][3])
    rows=[]
    for i in order.permutation(len(records)):
        k,f,img,rec=records[i]
        for name in order.permutation(['inverse','correct']):
            start=time.perf_counter_ns();g,out=call(name,img,rec);ms=(time.perf_counter_ns()-start)/1e6
            assert out.shape==(216,384,3) and out.dtype==np.uint8
            rows.append(dict(route=k,frame=int(f),method=str(name),ms=ms,strong=strength(g)>=CUTOFF))
    summary={}
    for name in ('inverse','correct'):
        summary[name]={}
        for key,subset in [('all',rows),('strong',[r for r in rows if r['strong']]),('lower',[r for r in rows if not r['strong']])]:
            vals=np.array([r['ms'] for r in subset if r['method']==name])
            summary[name][key]=dict(n=len(vals),p50=float(np.median(vals)),p95=float(np.quantile(vals,.95)),
                                     within_20ms=int(np.sum(vals<=20)))
    save(HERE/'timing.json',dict(affinity=sorted(os.sched_getaffinity(0)),threads=3,
         clock='host perf_counter_ns, native delivered 200Hz FLU packets through full uint8 RGB, eight warm-ups per method',
         summary=summary,rows=rows))
    val=read(HERE/'validation-evaluation.json')
    ratio=val['correct_minus']['inverse']['strong']['mse_ratio']
    mean=val['correct_minus']['teacher']['all']['route_mean_delta']
    weak=val['weak_bypass_mismatches'];p95=summary['correct']['all']['p95']
    passed=dict(strong_mse_reduction_at_least_13pct=(ratio<=.87),mean_to_teacher_at_least_minus_010=(mean>=-.10),
         exact_weak_bypass=(weak==0),p95_at_most_20ms=(p95<=20.))
    save(HERE/'decision.json',dict(criteria=passed,all_pass=all(passed.values()),heavy_reduction=1-ratio,
         mean_diff_teacher=mean,weak_mismatches=weak,p95_ms=p95,candidate_sha=digest(HERE/'models/correct.pt')))
    print('timing/decision',summary,passed,flush=True)

if __name__=='__main__':
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    stage=sys.argv[1]
    if stage in ('train','validation'):bench(stage)
    elif stage=='timing':timing()
    else:raise ValueError(stage)
