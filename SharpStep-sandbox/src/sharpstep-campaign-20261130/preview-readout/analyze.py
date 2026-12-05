from pathlib import Path
import argparse
import json
import os
import time
import cv2
import numpy as np
from sample import H,read,save,phase
from predict import clocks,inputs,fit,calc
from matcher import addresses,grab,fit_match,full_lk,outcome
def records(which):
    des,_=phase(which);cases={}
    for spec in des['clips']:
        with np.load(H/which/'frames'/(spec['clip_id']+'.npz')) as f:z={k:f[k] for k in f.files}
        obs={k:v for k,v in z.items() if k not in ('truth_uv','truth_visible','frames')}
        tag={k:inputs(obs,v) for k,v in clocks(float(z['target'])).items()}
        cases[spec['clip_id']]=(spec,z,tag)
    return cases
def train(cases,filter_family=None):
    weights={}
    for clock in next(iter(cases.values()))[2]:
        xx=[];yy=[]
        for sp,z,tt in cases.values():
            if sp['family']==filter_family or not (tt[clock]['seen'] and z['truth_visible']):continue
            pp=tt[clock];xx.append(pp['features']);yy.append(z['truth_uv']-(pp['blind']+pp['inc']))
        weights[clock]=fit(xx,yy)
    return weights
def estimate(r,w):
    delta=calc(r,w)
    return dict(sensor=r['blind']+delta,plan=r['blind']+r['inc']+delta,wrong=r['blind']+r['bad']+delta,
        prior=r['blind'],current=r['current'],gyro=r['gyro'],gyro_plan=r['blind']+r['inc'],prior_multi=[p+delta for p in r['all_predictions']],
        mix=r['blind']+.5*delta,mix_plan=r['blind']+.5*delta+r['inc'])
def analyze(which):
    cases=records(which);des,_=phase(which);families=des['families'];rr=[]
    if which=='dev':
        weights={f:train(cases,f) for f in families}
        save(H/'dev/fitted.json',train(cases))
    else:
        w=read(H/'dev/fitted.json');weights={f:w for f in families}
    for key,(s,z,tc) in cases.items():
        predictions={k:estimate(v,weights[s['family']][k]) for k,v in tc.items()};late=predictions['complete']['mix'];frames=z['frames'];prev,cur=frames[-2:];pt=z['track'][-1]
        good=z['good'][-1];truth=z['truth_uv'];seen=z['truth_visible']
        lk=full_lk(prev,cur,pt,late);table={};gd={};support={}
        for clk,pp in predictions.items():
            if clk=='complete':continue
            geom={};treat={};mask_table={}
            for name in ('sensor','plan','wrong','prior','current','gyro','gyro_plan','mix','mix_plan'):
                xy=pp[name];geom[name]=float(min(48.,np.linalg.norm(xy-truth)/2)) if seen else 48.
                opts=('strip','box','static_strip','static_box')
                for k in opts:
                    rec=addresses(k,xy,None);ck=tuple(rec)
                    if ck not in mask_table:
                        tiles=grab(cur,rec)
                        assert sum(tile.nbytes for _,_,tile in tiles)==3456
                        mask_table[ck]=fit_match(prev,pt,tiles,rec,late)
                    hit=mask_table[ck];treat[name+'_'+k]=hit
            rec=addresses('three',None,pp['prior_multi']);tiles=grab(cur,rec);assert sum(x.nbytes for _,_,x in tiles)==3456
            treat['three_prior']=fit_match(prev,pt,tiles,rec,late)
            treat['full']=fit_match(prev,pt,grab(cur,[(0,0,384,216)]),None,late)
            treat['full_lk']=lk
            # Save all actual address choices (including duplicate-address controls) for wire replay.
            support[clk]=dict(last=int(tc[clk]['last']),cut=float(tc[clk]['cut']),same_plan_sensor=bool(np.array_equal(pp['sensor'],pp['plan'])),
                     predicted={k:np.array(v).tolist() for k,v in pp.items()},read_sensor_box=addresses('box',pp['sensor'],None))
            table[clk]=treat;gd[clk]=geom
        rr.append(dict(key=key,family=s['family'],branch=s['branch'],goal=float(z['target']),onset=float(z['onset']),truth=truth.tolist(),visible=bool(seen),
                       good=bool(good),latest_source=pt.tolist(),late=late.tolist(),geometry=gd,support=support,hits=table))
    save(H/which/'traces.json',rr)
if __name__=='__main__':
    import sys
    analyze(sys.argv[1])
