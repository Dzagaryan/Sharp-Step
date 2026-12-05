"""Enumerate every registered real-video sequence. Share identical LK prefix states only."""
from pathlib import Path
import argparse,json,os,sys
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np
H=Path(__file__).resolve().parent;R=H.parent;B=R/'north-star-common-landmark-optics-dev-v1'
sys.path.insert(0,str(B))
from score_board import points,reproject,calibrated,track_metric
from placement import D,PHYS,geometry,read
from schedule import DURATIONS
SCHED=read(H/'schedules.json')
SAVED=read(B/'results.json')['families']
SETTINGS=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.002))
def collect(spec):
    name=spec['clip_id'];source=B/'images'/name;f=spec['family']
    _,_,pos,rot,_=geometry(PHYS,spec);pos=pos[48:60];rot=rot[48:60]
    sharp=np.load(source/'sharp.npy');depth=np.load(source/'depth.npy');ids=np.load(source/'id.npy')
    gray=lambda v:[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in v]
    gsharp=gray(sharp);b=dict(pos=pos,rot=rot,depth=depth,id=ids,gray={'sharp':gsharp})
    _,xyz,first=points(b);uv,inview=reproject(b,xyz,first)
    selected=np.zeros(iv:=len(xyz),bool)
    for pt in SAVED[f]['points']:
        n=pt['id']
        np.testing.assert_allclose(xyz[n],pt['xyz_m'],rtol=0,atol=1e-12)
        assert first[n]==pt['surface_id'] and inview[n];selected[n]=True
    truth=uv[:,inview];selected=selected[inview];alive=calibrated(b['gray'],truth)
    assert np.all(alive[selected])
    banks={};photo={}
    for ms in DURATIONS:
        rgb=np.load(source/f'photon{ms}.npy');banks[ms]=gray(rgb)
        d=(rgb.astype('f4')-sharp)**2
        err=np.stack([d.mean(axis=(1,2,3),dtype='f8'),d[:,8:-8,8:-8].mean(axis=(1,2,3),dtype='f8')],axis=1)
        photo[ms]=10*np.log10(255**2/err)
    return banks,photo,truth,selected
def step(prev,cur,tr,pt,flow,alive):
    n=len(pt);err=np.full(n,np.nan,dtype='f4')
    if not flow.any():return pt,flow,alive,err
    fut,yes,_=cv2.calcOpticalFlowPyrLK(prev,cur,pt,None,**SETTINGS)
    back,no,_=cv2.calcOpticalFlowPyrLK(cur,prev,fut,None,**SETTINGS)
    flow=flow&(yes[:,0].astype(bool)&no[:,0].astype(bool)&(np.linalg.norm(back[:,0]-pt[:,0],axis=1)<=2.))
    err[flow]=np.linalg.norm(fut[:,0]-tr,axis=1)[flow]
    return fut,flow,alive&flow&(err<=1.5),err
def work(job):
    spec,cpu,out,engine=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    banks,photo,truth,mask=collect(spec);m=len(SCHED);table=np.zeros((m,5),'f8')
    ref=SAVED[spec['family']]['routes'][spec['branch']];n=int(mask.sum())
    def natural(seq):
        return track_metric([banks[ms][j] for j,ms in enumerate(seq)],truth,mask)
    for i,ms in enumerate(DURATIONS):
        target=ref['groups']['common'][f'photon{ms}'];check=natural([ms]*12)
        assert n==target['eligible']==check['eligible'] and abs(target['epe']-check['epe'])<1e-10
    sources=natural(ref['exposure_S']);assert abs(sources['epe']-ref['groups']['common']['S']['epe'])<1e-10
    for ix,seq in enumerate(SCHED):
        tab=np.stack([photo[ms][j] for j,ms in enumerate(seq)]).mean(axis=0)
        table[ix,2:4]=tab
        if engine=='reference':
            a=natural(seq);table[ix,[0,1,4]]=[a['epe'],a['retention'],a['retained']]
    if engine=='prefix':
        lookup={tuple(s):i for i,s in enumerate(SCHED)}
        prefixes={tuple(s[:k]) for s in SCHED for k in range(1,13)}
        def walk(seq,pt,flow,alive):
            t=len(seq);cur=seq[-1]
            for ms in DURATIONS:
                new=seq+(ms,)
                if new not in prefixes:continue
                fu,fl,al,er=step(banks[cur][t-1],banks[ms][t],truth[t],pt,flow,alive)
                if t<11:walk(new,fu,fl,al)
                else:
                    i=lookup[new];de=np.clip(np.nan_to_num(er[mask]/2,nan=2.),0,2).mean(dtype='f8')
                    table[i,[0,1,4]]=[de,float(al[mask].mean()),int(al[mask].sum())]
        for m0 in DURATIONS:
            ones=np.ones(truth.shape[1],bool);walk((m0,),truth[0,:,None].copy(),ones,ones)
    for i,ms in enumerate(DURATIONS):
        k='photon'+str(ms);e=ref['groups']['common'][k];p=ref['photo'][k]
        np.testing.assert_allclose(table[i],[e['epe'],e['retention'],p['full'],p['crop8'],e['retained']],atol=2e-10,rtol=0)
    np.save(out/(spec['clip_id']+'.npy'),table)
    return spec['clip_id']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('engine',choices=['reference','prefix']);p.add_argument('--cpus',default='14,16,18');v=p.parse_args()
    v.out.mkdir(parents=True,exist_ok=True);cs=list(map(int,v.cpus.split(',')))
    with ProcessPoolExecutor(len(cs)) as x:
        for k in x.map(work,[(s,cs[i%len(cs)],v.out,v.engine) for i,s in enumerate(D['clips'])]):print(k,flush=True)
