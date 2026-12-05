import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import sys

import cv2
import numpy as np
from models import HERE,RUNS,OFFSETS,CommandModel,command_source,reference

OPT=RUNS/'four-stage-rates-optics-v1'
sys.path.insert(0,str(OPT))
from run import StreamPredictor,Profile,project_refs,track,psnr
from pipeline import choose_ms,rectify,restore
from summary import interval
from gyro import PhysicalGyroPredictor

QUALITY=['full_db','crop8_db','epe','retention_pp']
SENSORS=['Bfast','Bgyro']


class Estimate:
    def __init__(self,rid,name):
        self.source=command_source(rid)
        self.sensors=None
        if name not in SENSORS:self.model=CommandModel(name)
        elif name=='Bfast':self.sensors=StreamPredictor(rid)
        else:self.sensors=PhysicalGyroPredictor(rid)
    def batch(self,cut,c):
        if self.sensors is None:return self.model.batch(self.source,cut,c)
        return self.sensors.batch('B',cut,c,Profile())[0]
    def own(self,cut,c):return self.batch(np.array([cut]),np.array([c]))[0]


def geometry(route,names):
    c=(np.arange(150)+.5)/30;y=reference(route,c)
    out={};prefix=0
    rng=np.random.default_rng(14325+route)
    for n in names:
        head=Estimate(route,n);row={}
        for stage,offset in OFFSETS.items():
            cut=c+offset
            e=head.batch(cut,c)-y
            row[stage]={nm:float(np.sqrt((e[:,sl]**2).sum(1).mean())) for nm,sl in [('linear',slice(0,3)),('angular',slice(3,6))]}
            if n not in SENSORS:
                for j in rng.choice(150,8,replace=False):
                    trimmed={k:tuple(v[h<=cut[j]+1.e-11] for v in (t,h,x)) for k,(t,h,x) in head.source.items()}
                    a=head.own(cut[j],c[j])
                    b=head.model.batch(trimmed,cut[j:j+1],c[j:j+1])[0]
                    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-11)
                    prefix+=1
        out[n]=row
    return out,prefix


def image_eval(rid,split,names):
    framepath=HERE/'acquisitions' if split=='VAL' else OPT/'acquisitions'
    with np.load(framepath/f'{rid}.npz') as z:d={k:z[k] for k in z}
    refs=project_refs(d)
    rows={};frame_rows=[]
    for name in names:
        engine=Estimate(rid,name);choose=[]
        variants={e:dict(rgb=[],db=[],raw_db=[]) for e in [8,20]}
        for k,center in enumerate(d['time']):
            choose.append(choose_ms(engine.own(center-1/30,center)))
            for expo,item in variants.items():
                twist=engine.own(center+(expo+8)/2000,center)
                raw=d[f'raw{expo}'][k]
                g,dx,dy=rectify(raw,twist)
                rgb=restore(g,dx,dy,expo)
                vals=psnr(rgb,d['sharp'][k])
                item['rgb'].append(rgb);item['db'].append(vals);item['raw_db'].append(psnr(raw,d['sharp'][k])[0])
                frame_rows.append(dict(route=rid,frame=int(d['frame_id'][k]),method=name,fixed_ms=expo,
                                    adaptive_choice=choose[-1],full_db=vals[0],crop8_db=vals[1]))
        result={}
        for setting,selection in [('8',[8]*24),('20',[20]*24),('adaptive',choose)]:
            rgbs=[variants[e]['rgb'][k] for k,e in enumerate(selection)]
            db=np.array([variants[e]['db'][k] for k,e in enumerate(selection)])
            gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in rgbs]
            ws=[track(gray[start:start+12],gt) for start,gt in zip((0,12),refs,strict=True)]
            count=sum(x['n'] for x in ws);digest=sha256()
            for rgb in rgbs:digest.update(rgb.tobytes())
            result[setting]=dict(full_db=float(db[:,0].mean()),crop8_db=float(db[:,1].mean()),
                        epe=None if not count else sum(w['epe_sum'] for w in ws)/count,
                        retention_pp=None if not count else 100*sum(w['retained'] for w in ws)/count,
                        n_tracks=count,short_count=selection.count(8),sha256=digest.hexdigest())
            if split=='TEST' and setting=='adaptive' and name in ('old','Bfast','Bgyro'):
                folder=OPT/('gyro-control' if name=='Bgyro' else '')/'scores'/str(rid)
                mode='A' if name=='old' else 'B'
                archived=json.loads((folder/f'{mode}_adaptive_200-200-200_d0_p0.json').read_text())
                assert archived['output_sha256']==digest.hexdigest(),(rid,name)
        rows[name]=result
    return rows,frame_rows


def score_6(rows,names):
    out={};ratios={}
    for n in names:
        out[n]={}
        for s in OFFSETS:
            out[n][s]={metric:interval([r[n][s][metric] for r in rows]) for metric in ('linear','angular')}
    for n in names:
        ratios[n]=float(np.mean([out[n][s][m]['mean']/out['old'][s][m]['mean'] for s in OFFSETS for m in ('linear','angular')]))
    return out,ratios


def optical_summary(rows,names):
    out={};paired={}
    for n in names:
        out[n]={};paired[n]={}
        for exp in ('8','20','adaptive','fixed_avg'):
            group={}
            def value(r,method,metric):
                if exp=='fixed_avg':
                    aa=r[method]['8'][metric];bb=r[method]['20'][metric]
                    return None if aa is None or bb is None else .5*(aa+bb)
                return r[method][exp][metric]
            for m in QUALITY:
                vals=[value(r,n,m) for r in rows]
                group[m]=interval([v for v in vals if v is not None])
            out[n][exp]=group
            paired[n][exp]={}
            for base in ('old','Bfast','Bgyro'):
                pair={}
                for m in QUALITY:
                    a=[(value(r,n,m),value(r,base,m)) for r in rows]
                    pair[m]=interval([x-y for x,y in a if x is not None and y is not None])
                paired[n][exp][base]=pair
    return out,paired


def timing(names,ids):
    cv2.setNumThreads(1)
    r=ids[0];sample={s:Estimate(r,s) for s in names};rng=np.random.default_rng(86334)
    records={s:[] for s in names}
    for j in range(520):
        center=.25+(j%110+.5)/30
        cut=center+[-1/30,.008,.014][j%3]
        for i in rng.permutation(len(names)):
            n=names[i];head=sample[n]
            t=perf_counter_ns();v=head.own(cut,center);ms=(perf_counter_ns()-t)/1e6
            assert v.shape==(6,)
            if j>=20:records[n].append(ms)
    return {n:dict(median_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95,method='inverted_cdf')),n=len(v)) for n,v in records.items()}


def main(split):
    cv2.setNumThreads(1)
    if split=='VAL':
        names=['old','ridge','mlp30',*SENSORS]
        geom_names=[*names,'mlp10','mlp20'];ids=list(range(41,51))
    else:
        decision=json.loads((HERE/'validation-decision.json').read_text())
        assert decision['passed'] and sha256((HERE/(decision['selected']+'.npz')).read_bytes()).hexdigest()==decision['sha256']
        names=['old',decision['selected'],*SENSORS];geom_names=names;ids=list(range(51,61))
    gs={};opt={};frames=[];prefix=0
    for rid in ids:
        g,audit=geometry(rid,geom_names);gs[str(rid)]=g;prefix+=audit
        q,rr=image_eval(rid,split,names);opt[str(rid)]=q;frames+=rr
    six,ratio=score_6(gs.values(),geom_names)
    means,paired=optical_summary(opt.values(),names)
    if split=='VAL':
        selected=min(['ridge','mlp30'],key=lambda n:ratio[n])
        p=paired[selected]['fixed_avg']['old']
        gate=dict(SixD=ratio[selected]<1,PSNR=p['full_db']['mean']>0,crop=p['crop8_db']['mean']>0,
                  epe=p['epe']['mean']<=.020,retention=p['retention_pp']['mean']>=-3)
        decision=dict(selected=selected,passed=all(gate.values()),gate=gate,sha256=sha256((HERE/(selected+'.npz')).read_bytes()).hexdigest(),
                      fixed_avg_difference={m:v['mean'] for m,v in p.items()})
        (HERE/'validation-decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    with (HERE/(split+'-frames.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(frames[0]));w.writeheader();w.writerows(frames)
    result=dict(split=split,velocity=six,velocity_index=ratio,image=means,paired=paired,timing=timing(names,ids),
                 causal_prefix_comparisons=prefix,route_velocity=gs,route_image=opt)
    (HERE/(split+'.json')).write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('split',choices=['VAL','TEST']);main(a.parse_args().split)
