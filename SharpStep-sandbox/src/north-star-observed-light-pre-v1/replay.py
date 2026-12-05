"""Train only on original recordings then causally choose from each variant and check fixed historical outcomes."""
import argparse
from pathlib import Path
import numpy as np
from generate import HERE,BASE,read,write,geom,native,nativetarget
from light_policy import Policy,fit,choose

def train(root):
    rec=[];supported=0
    for n in range(1,9):
        z=read(root/'data'/f'{n:02d}.json');assert z['key']==f'{n:02d}'
        x=np.asarray(z['obs']);p=np.asarray(z['photos'])
        for j,(l,off) in enumerate(z['variants']):
            assert off==0
            ws=z['fixed'][j];supported+=sum(w['support']>0 for w in ws)
            for i in range(2,150):
                m=[z['bits'][k][i] for k in 'SFB']
                v=ws[i//12]['fixed'] if i<144 else None
                d=v[1]['epe_px192']-v[0]['epe_px192'] if v and v[0] else None
                delta=(p[j,0,i]-p[j,1,i]).tolist()
                for last in range(2):
                    rec.append((x[j,last,i-2,0],j,m,delta,d))
    model=fit(rec);model['training']=dict(clips=list(range(1,9)),physical_frames=1200,sample_rows=len(rec),eligible_exposures_by_light=supported)
    write(root/'model.json',model)

def sequence(model,obs,centers,bits=None):
    arm=Policy(model);choices=[];sources=[]
    for i,center in enumerate(centers):
        ms,evidence=arm.prepare(i,center,None if bits is None else bits[i]);choices.append(ms);sources.append(evidence)
        arm.accept(i,center,ms,float(obs[0 if ms==8 else 1,i,0]))
        assert center-.020<center-ms/2000
    return choices,sources

def test(k,root):
    z=read(root/'data'/(k+'.json'));cache=Path((root/'cache-root.txt').read_text().strip());gray=np.load(cache/(k+'.npy'),mmap_mode='r')
    hist=read(BASE/'scores'/(k+'.json'))['records'];orig=read(nativetarget()/'scores'/(k+'.json'))
    model=read(root/'model.json');centers,_,_,_,_,wins,_=geom(k);records={}
    for j,(level,offset) in enumerate(z['variants']):
        camera=z['obs'][j];obs=np.asarray(camera);photo=np.asarray(z['photos'][j])
        schedules={n:orig['schedules'][n] for n in ('fixed8','fixed20','frame-S','frame-F','frame-B')}
        evidence={};summary={}
        for m in ['L','S','F','B']:
            x,e=sequence(model,obs,centers,None if m=='L' else z['bits'][m])
            schedules[m]=x;evidence[m]=e
            # Modifying every unchosen exposure cannot change either the choices or the observations sent to policy.
            alt=obs.copy()
            for i,ms in enumerate(x):alt[1-(ms==20),i,0]=12345.
            y,e2=sequence(model,alt,centers,None if m=='L' else z['bits'][m])
            assert x==y and e==e2
            for i in (0,1,23,88,149):
                short,proof=sequence(model,obs[:,:i+1],centers[:i+1],None if m=='L' else z['bits'][m][:i+1])
                assert short==x[:i+1] and proof==e[:i+1]
            estimates=[float(np.exp(v[2])) for v in e if v is not None]
            summary[m]=dict(estimated_e8_median=float(np.median(estimates)),estimated_e8_q10_q90=np.quantile(estimates,[.1,.9]).tolist(),selected8=sum(ms==8 for ms in x))
        oracle=[20,20]+[choose(model['oracle'][[50,200,1000,5000].index(level)])]*148
        schedules['light-oracle']=oracle
        scores=[];mphotos={n:[photo[int(ms==20),i].tolist() for i,ms in enumerate(s)] for n,s in schedules.items()}
        for w,(f,ray,tr,keep) in enumerate(wins):
            memo={};vv={}
            for n,s in schedules.items():
                p=tuple(s[f:f+12])
                if p not in memo:memo[p]=native.metric(*native.follow_tracks([gray[j,int(ms==20),f+a] for a,ms in enumerate(p)],tr,2.),keep) if keep.any() else None
                vv[n]=memo[p]
            ref=hist[f'{level}-{offset}']['windows'][w]
            for n in ('fixed8','fixed20','frame-S','frame-F','frame-B'):assert vv[n]==ref['scores'][n]
            scores.append(dict(first=f,ray=ray,support=int(keep.sum()),scores=vv))
        for n in ('fixed8','fixed20','frame-S','frame-F','frame-B'):
            np.testing.assert_array_equal(mphotos[n],hist[f'{level}-{offset}']['photo'][n])
        records[f'{level}-{offset}']=dict(schedules=schedules,sources=evidence,windows=scores,photos=mphotos,diagnostics=summary,
                    raw_channel_mean_by_ms=obs[:,:,1].mean(1).tolist(),raw_estimated_e8_median_by_ms=np.median(np.exp(obs[:,:,0]),axis=1).tolist())
    write(root/'scores'/(k+'.json'),dict(key=k,records=records))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('kind');a.add_argument('--root',type=Path,default=HERE);v=a.parse_args()
    if v.kind=='train':train(v.root)
    else:test(v.kind,v.root)
