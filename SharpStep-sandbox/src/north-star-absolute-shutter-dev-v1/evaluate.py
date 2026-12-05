"""Frozen policy replay on all old/new siblings and the exact existing native outcomes."""
import hashlib
import subprocess
import numpy as np
from policy import HERE,RUNS,read,save,motion_features,scheduled_turn,lock_time,use_short

CENTER=36.5/30
LOCK=lock_time(CENTER)
assert abs(LOCK-1.195)<1e-10
TRANSFER=RUNS/'north-star-turn-stop-transfer-v1'
OLD=RUNS/'north-star-preview-confirm-v1'
OLD_TABLES=RUNS/'north-star-turn-stop-optics-v1'
NEW=RUNS/'north-star-turn-stop-native-v1'
ARMS=('absolute_C','absolute_S','yaw_C','S2','S8')
BRANCH=('positive','negative','hold')
METRICS=('full','crop')
TIMES={ms:CENTER+((np.arange(24)+.5)/24-.5)*ms/1000 for ms in (2,8)}
BOUNDS=np.unique(np.r_[CENTER-1/60,TIMES[2],TIMES[8],CENTER,CENTER+1/60])
assert len(BOUNDS)==51


def uniform_quality(table,ms):
    out={k:0. for k in METRICS}
    for l,r in zip(BOUNDS[:-1],BOUNDS[1:]):
        event=(l+r)/2; grade='stop' if event<=CENTER else 'go'
        row=table[str(ms)][str(int(np.sum(TIMES[ms]>=event)))]
        for k in METRICS:
            out[k]+=(r-l)*30*row[k+'_'+grade+'_db']
    return out


def signature(path):
    h=hashlib.sha256()
    with np.load(path) as a:
        t=a['time_s']; tick=np.rint(t*200).astype(int)
        for name,step,lag in [('imu',20,.020),('joints',4,.020),('contacts_n',2,.005)]:
            good=(tick%step==0)&(t+lag<=LOCK+1e-10)
            h.update(t[good].tobytes()); h.update(a[name].reshape(len(t),-1)[good].tobytes())
    return h.hexdigest()


def one(cohort,number,branch,weights):
    tag=f'{number:02d}-{branch}'
    if cohort=='old':
        folder=OLD/'cases'/('confirm-'+tag)
        events=read(folder/'preview-events.json')['events']
        mixtures=read(OLD_TABLES/'cases'/('confirm-'+tag+'.json'))['mixtures']
    else:
        folder=NEW/'cases'/('turnstop-'+tag+'-S8')
        events=read(NEW/'cases'/('turnstop-'+tag+'-C')/'preview-events.json')['events']
        mixtures=read(TRANSFER/'cases'/('turnstop-'+tag+'.json'))['new_table']
    path=folder/'physics/trajectory.npz'
    feature=motion_features(path,[CENTER])[0]
    yaw=scheduled_turn(events,CENTER,LOCK)
    short=use_short(feature,weights['threshold_px'])
    assert yaw==(branch!='hold')
    ms=dict(absolute_C=2 if short or yaw else 8,absolute_S=2 if short else 8,yaw_C=2 if yaw else 8,S2=2,S8=8)
    result=dict(route=number,branch=branch,score=feature,sensor_sha=signature(path),in_train_range=weights['score_min']<=feature<=weights['score_max'],
                yaw_packet=yaw,selected_ms=ms,quality={a:uniform_quality(mixtures,x) for a,x in ms.items()})
    if cohort=='new':
        physical={}
        for shutter in (2,8):
            source='turnstop-'+tag+'-S'+str(shutter)
            d=read(NEW/'image-scores'/(source+'.json'))
            metric=d['metrics']['restored']
            physical[shutter]=dict(source=source,age_ms=d['age_event_ms'],center_age_ms=d['age_center_ms'],advance_cm=100*d['advance_m'],
                eligible=metric['eligible'],retained=metric['retained'],retention=metric['retention'],epe=metric['epe'])
        result['physical']={arm:physical[v] for arm,v in ms.items()}
    return result


def summarize(rows):
    routes=[]
    for number in range(1,13):
        group=[r for r in rows if r['route']==number]
        assert len(group)==3 and len({r['sensor_sha'] for r in group})==len({r['score'] for r in group})==1
        arms={a:{m:float(np.mean([r['quality'][a][m] for r in group])) for m in METRICS} for a in ARMS}
        gap={a:{m:arms[a][m]-max(arms['S2'][m],arms['S8'][m]) for m in METRICS} for a in ARMS}
        routes.append(dict(route=number,score=group[0]['score'],in_train_range=group[0]['in_train_range'], arms=arms,over_best=gap))
    output={}
    for a in ARMS:
        gaps={m:np.array([r['over_best'][a][m] for r in routes]) for m in METRICS}
        output[a]=dict(n_short=sum(r['selected_ms'][a]==2 for r in rows),n_short_hold=sum(r['selected_ms'][a]==2 and r['branch']=='hold' for r in rows),
            means={m:float(np.mean([r['arms'][a][m] for r in routes])) for m in METRICS},
            delta_best={m:float(g.mean()) for m,g in gaps.items()},
            both_half=int(((gaps['full']>=.5)&(gaps['crop']>=.5)).sum()))
    return dict(routes=routes,n_in_train_range=sum(r['in_train_range'] for r in routes),
                score_range=[min(r['score'] for r in routes),max(r['score'] for r in routes)],arms=output)


def physical_summary(rows):
    out={}; gains={}
    for a in ARMS:
        vals=[r['physical'][a] for r in rows]
        ok=[r for r in vals if r['eligible']]
        score_sum=sum(r['epe'] for r in ok);n=len(vals);missing=n-len(ok)
        out[a]=dict(applied=n,mean_event_age_ms=float(np.mean([r['age_ms'] for r in vals])),p95_event_age_ms=float(np.percentile([r['age_ms'] for r in vals],95)),
            mean_center_age_ms=float(np.mean([r['center_age_ms'] for r in vals])),p95_center_age_ms=float(np.percentile([r['center_age_ms'] for r in vals],95)),
            mean_advance_cm=float(np.mean([r['advance_cm'] for r in vals])),supported=len(ok),eligible=sum(r['eligible'] for r in vals),retained=sum(r['retained'] for r in vals),
            conditional_mean_epe=float(score_sum/len(ok)),conditional_mean_retention=float(np.mean([r['retention'] for r in ok])),
            epe_bounds=[score_sum/n,(score_sum+2*missing)/n])
    for a in ARMS[1:]:
        differences=[];equal=0
        for r in rows:
            ref=r['physical'][a];test=r['physical']['absolute_C']
            if test['source']==ref['source']:
                differences.append((0.,0.));equal+=1
            else:
                iv=lambda x:(x['epe'],x['epe']) if x['epe'] is not None else (0.,2.)
                low,high=iv(ref);u,v=iv(test);differences.append((low-v,high-u))
        gains[a]=dict(paired_epe_gain_bounds=np.mean(differences,axis=0).tolist(),same_physical_sibling=equal,
            p95_age_gain_ms=out[a]['p95_event_age_ms']-out['absolute_C']['p95_event_age_ms'])
    return dict(arms=out,absolute_C_vs=gains)


def main():
    subprocess.run(['sha256sum','--quiet','-c','threshold.sha256'],cwd=HERE,check=True)
    weights=read(HERE/'threshold.json')
    rows={c:[one(c,i,b,weights) for i in range(1,13) for b in BRANCH] for c in ('old','new')}
    results={c:summarize(r) for c,r in rows.items()}
    frozen=read(TRANSFER/'results.json')
    for c in rows:
        for m in METRICS:
            assert abs(results[c]['arms']['yaw_C']['delta_best'][m]-frozen['cells'][c+'_uniform']['gaps'][m]['mean'])<1e-8
    save(HERE/'results.json',dict(arms=list(ARMS),cohorts=results,new_native=physical_summary(rows['new']),rows=rows))

if __name__=='__main__':
    main()
