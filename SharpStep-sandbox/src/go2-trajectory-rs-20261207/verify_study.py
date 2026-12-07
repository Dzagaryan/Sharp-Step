"""Recompute paired endpoints from saved outputs; audit frame IDs, clocks and inputs."""
import csv, json, hashlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import cv2, numpy as np, scipy, torch
from camera import ROOT, LEADS, GROUPS, TAU, times, relpose
from metrics import METRICS, mse, summary
from signals import route, observation, NOMINAL, available_counts
from fit import restore
from aggregate import counts_masks, write
from rectify import RS, curves, project, visibility, paint, TIM, UV, dense_path
def rows(p):
    with (ROOT/p).open() as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def main():
    routes={r['key']:r for r in json.loads((ROOT/'routes.json').read_text())}
    sel=json.loads((ROOT/'selection.json').read_text())
    models=list(sel['scores']); effects=rows('scores/test/effects.csv')
    E={(r['name'],int(r['lead']),r['metric']):r for r in effects if r['group']=='all'}
    meta=np.genfromtxt(ROOT/'arrays_causal/test/ids.csv',names=True,encoding='utf8',dtype=None,delimiter=',')
    fam=np.array([routes[k]['id'] for k in meta['route']]); ids=list(zip(meta['route'],meta['center'],meta['lead']))
    assert len(set(ids))==len(ids)
    cohorts=[set((k,t) for k,t,h0 in ids if h0==h) for h in LEADS]
    assert all(c==cohorts[0] for c in cohorts)
    split={s:{r['id'] for r in routes.values() if r['split']==s} for s in ('train','val','test')}
    assert not (split['train']&split['test'] or split['val']&split['test'] or split['val']&split['train'])
    sample=np.arange(0,len(ids),137);truth=np.load(ROOT/'arrays_causal/test/y.npy',mmap_mode='r')
    extra=[];bestposes=None
    for name in models:
        with np.load(ROOT/f'scores/test/{name}.npz') as ff:
            err=ff['mse']; pose=ff['pose']
        assert err.shape==(2,len(ids),3)
        for flag in (0,1):np.testing.assert_allclose(mse(pose[flag,sample],truth[sample]),err[flag,sample],rtol=2e-5,atol=2e-8)
        for lead in LEADS:
            v=meta['lead']==lead
            for metric,arr in zip(METRICS,summary(fam[v],err[0,v],err[1,v])):
                old=E[name,lead,metric]
                np.testing.assert_allclose(arr,[float(old[k]) for k in ('sensors','commands','gain','low','high','percent','pct_low','pct_high')],rtol=1e-8,atol=1e-8)
        if name==sel['best']:
            bestposes=pose[1];t=meta['center']
            v=(meta['lead']==8)&np.array([r.split('-')[1]!='push' for r in meta['route']])
            onset=np.array([routes[k]['onset'] for k in meta['route']])
            v&=(t-18<=onset)&(t+10>onset)&(t-18>=onset-60)
            for g,flag in [('three',v)]+[(s,v&np.array([k.endswith(s) for k in meta['route']])) for s in ('keep','stop','reverse')]:
                for m,stat in zip(METRICS,summary(fam[flag],err[0,flag],err[1,flag])):
                    extra.append(dict(group=g,metric=m,n=int(flag.sum()),families=len(set(fam[flag])),routes=len(set(meta['route'][flag])),sensors=stat[0],commands=stat[1],gain=stat[2],lo=stat[3],hi=stat[4]))
    write('strict-fork.csv',extra)
    tests=[r for r in routes.values() if r['split']=='test']
    q=tests[0];xx=observation(q,np.array([2000,3000,4000]),20,8,NOMINAL)
    x=[torch.from_numpy(a) for a in xx];y=[a.clone() for a in x];y[1].fill_(970);y[4].fill_(-300)
    for n in models[:-1]:
        model=restore(n,'cpu')
        with torch.no_grad():torch.testing.assert_close(model(x,torch.zeros(3)),model(y,torch.zeros(3)),atol=0,rtol=0)
    grid=json.loads((ROOT/'rates/grid.json').read_text()); assert len(grid)==504
    counts=[];census=defaultdict(lambda:np.zeros(6,dtype='i8'));clocks={}
    for i,sp in enumerate(grid):
        h=sp['exp']
        if h not in clocks:
            with np.load(ROOT/f'rates/ids-{h}.npz') as z:clocks[h]=(z['route'],z['center'])
        keys,ts=clocks[h]
        with np.load(ROOT/f'rates/{i:03}.npz') as z:
            c=z['counts'];assert z['mse'].shape==(3,2,len(keys),3) and np.array_equal(z['models'],sel['top3'])
        assert np.all(c[:,[3,7,11,15]]==c[:,[1,5,9,13]]+c[:,[2,6,10,14]])
        v=keys==q['key'];pr=tuple(sp[k] for k in ('imu','cmd','enc','foot','phase'))
        np.testing.assert_array_equal(c[v],available_counts(q,ts[v],h,pr))
        for label,b in counts_masks(c).items():
            if b.any():
                z=c[b];v=census[label];v+=[len(z),z[:,16].sum(),(z[:,15]>0).sum(),((z[:,[2,6,10]].sum(1))>0).sum(),z[:,0].sum(),z[:,1].sum()]
        counts.append(dict(id=i,**sp,frames=len(c),**{f'{stream}_{k}':float(c[:,j*4+t].mean()) for j,stream in enumerate(('imu','joint','foot','motor')) for t,k in enumerate(('sampled','sampled_delivered','late','delivered'))},active_plan=float(c[:,16].mean())))
    write('clock-means.csv',counts);write('clock-strata.csv',[dict(bin=k,**dict(zip(('visits','plan','motor_new','late_sensor','imu_sampled','imu_timely'),map(int,v)))) for k,v in census.items()])
    rsel=json.loads((ROOT/'rectification/selection.json').read_text());full={}
    for key in [n['key'] for n in tests]:
        cases=defaultdict(list)
        for r in rows(f'rectification/test/{key}.csv'):cases[r['path'],r['depth'],r['method']].append((int(r['center']),float(r['raw']),int(r['visible'])))
        assert len(cases)==60 and len({tuple(sequence) for sequence in cases.values()})==1
        full.update({(key,t):raw for t,raw,n in next(iter(cases.values()))})
    assert set(zip(*clocks[20]))==set(full)
    t2rows=rows('tables/rs.csv')
    assert len([r for r in t2rows if r['group']=='all'])==60
    # Representative example: maximal uncorrected error on test, disclosed in the caption.
    k,t=max(full,key=full.get);idx=ids.index((k,t,8))
    with np.load(ROOT/f'images/{k}/{t}.npz') as zz: a=dict(zz)
    line=dense_path(bestposes[idx],TIM);quad=curves(line,bestposes[idx])[3]
    pred,z=project(quad,a['stereo'],True);rgb,coverage=paint(pred,z,a['left'])
    gold=relpose(route(k)[0],np.array([t]),20*TIM)[0];ref,refz=project(gold,a['z']);keep=visibility(ref,refz,a)
    err=np.linalg.norm(pred-ref,axis=2);assert abs(float(err[keep].mean())-next(float(r['error']) for r in rows(f'rectification/test/{k}.csv') if int(r['center'])==t and r['path']=='best' and r['depth']=='stereo' and r['method']=='differential'))<1e-6
    strip=np.concatenate((a['left'],rgb,a['sharp']),axis=1)
    cv2.imwrite(str(ROOT/'tables/example.png'),cv2.cvtColor(strip,cv2.COLOR_RGB2BGR))
    ver=dict(routes=len(routes),split={k:len(v) for k,v in split.items()},test_frame_ids=len(cohorts[0]),exposure_cutoffs=len(LEADS),matched_pairs_checked=len(E),command_mask_invariant_models=len(models)-1,clock_profiles=len(grid),rs_cases=60,rs_frame_ids=len(full),sampled_pose_rows_per_model=len(sample),example=dict(route=k,center=t,raw=full[k,t],corrected=float(err[keep].mean())),versions=dict(torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,cv2=cv2.__version__),utc=datetime.now(timezone.utc).isoformat())
    (ROOT/'verification.json').write_text(json.dumps(ver,indent=2))
    print(json.dumps(ver))
if __name__=='__main__':main()
