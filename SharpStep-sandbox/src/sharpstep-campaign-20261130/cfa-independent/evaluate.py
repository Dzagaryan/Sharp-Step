from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import json
import os
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
TRAIN=HERE.parent/'cfa-restoration'
sys.path.insert(0,str(TRAIN))
import evaluate_bank as ev
from cfa import SITES,LEVELS,mosaic,mhc,to8,stream,filter_planes
from fast import FastRestore,History,photon

def corrected(v):
    return (v.astype('f4')-128)*(255./3840)

def standalone(raw8,l,ms):
    plain,aware=stream(raw8,l,ms)
    return plain,aware

def detail(v,dose):
    items=ev.build(v,dose)
    return np.stack([ev.previous.restore_color(q) for q in items['four_detail']])

def raw12_outputs(a,l,ms):
    val=corrected(a);dose=l*ms/8
    raw8=to8(val)
    naive,aware=standalone(raw8,l,ms)
    lin=np.stack([to8(mhc(v)) for v in val])
    de=np.stack([to8(mhc(filter_planes(v,l,ms))) for v in val])
    return dict(raw8_detail_planes=detail(aware[...,3:6].copy(),dose),
                raw8_detail_post=detail(naive[...,3:6].copy(),dose),
                raw8_bilinear=naive[...,:3].copy(),raw12_mhc=lin,raw12_plane_photon=de,
                raw12_four=np.stack(ev.build(de,dose)['four']),raw12_detail=detail(de,dose))

def dense_outputs(a,l,ms,mult):
    dose=l*ms/8*mult
    plain=[];denoised=[];bil=[]
    for code in a:
        val=corrected(code);clean=filter_planes(val,l*mult,ms)
        # Keep signed black-corrected data until after linear reconstruction and resize.
        def down(q):
            return to8(cv2.resize(q,(384,216),interpolation=cv2.INTER_AREA))
        plain.append(down(mhc(val)));denoised.append(down(mhc(clean)))
        bil.append(down(cv2.cvtColor(code,cv2.COLOR_BayerRGGB2RGB).astype('f4')*(255./3840)-128*(255./3840)))
    hist=np.stack(denoised)
    return {'mhc':np.stack(plain),'bilinear':np.stack(bil),'plane_photon':hist,'detail':detail(hist,dose),'four':np.stack(ev.build(hist,dose)['four'])}

def load_small():
    nets={}
    for tag in ('cfa','plain','spatial','prior'):
        path=TRAIN/'weights'/tag/'step-4000.pt' if tag!='prior' else HERE.parent/'fast-restoration/weights/841135/video.pt'
        model=FastRestore().eval().to(memory_format=torch.channels_last)
        model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'));nets[tag]=model
    return nets

def run(job):
    kind,keys,cores=job
    cv2.setNumThreads(1);os.sched_setaffinity(0,set(cores));torch.set_num_threads(len(cores))
    cfg=json.loads((HERE.parent/'variance-bm3d/selection.json').read_text())
    nets=load_small() if kind=='small' else {}
    if kind=='five':
        runtime=ev.five_runtime()
        while not (TRAIN/'weights/five/complete.json').exists():
            time.sleep(2)
        deep=runtime.FiveFrames(False).eval().to(memory_format=torch.channels_last)
        deep.load_state_dict(torch.load(TRAIN/'weights/five/step-4000.pt',map_location='cpu',weights_only=True))
    for k in keys:
        folder=HERE/'images'/k
        while not (folder/'complete.json').exists():
            time.sleep(1)
        for start in json.loads((folder/'complete.json').read_text())['windows']:
            dest=HERE/'scores'/kind/k/f'{start}.json'
            if dest.exists():
                continue
            with np.load(folder/f'{start}.npz') as ar:
                sharp=ar['sharp'];gt=ar['truth'];n=int(ar['n_all']);layers={}
                for l,ms in LEVELS:
                    raw=ar[f'raw_{l}'];r8=to8(corrected(raw));dose=l*ms/8
                    if kind=='classical':
                        out=raw12_outputs(raw,l,ms)
                    elif kind=='ideal':
                        q=ar[f'ideal_rgb_{l}']
                        for rr,qq in zip(raw,q):
                            np.testing.assert_array_equal(mosaic(qq),rr)
                        rgb=to8(corrected(q))
                        ph=np.stack([photon.filter_rgb_exact(u,l,ms) for u in rgb])
                        out=dict(ideal_raw=rgb,ideal_photon=ph,ideal_four=np.stack(ev.build(ph,dose)['four']),ideal_detail=detail(ph,dose))
                    elif kind=='bm':
                        amount=float(cfg[str(l)]['by_shutter'][str(ms)].split('/')[1])
                        b=ev.plane_bm(r8,l,ms,amount)
                        bil=np.stack([cv2.cvtColor(q,cv2.COLOR_BayerRGGB2RGB) for q in r8])
                        post=ev.bm3d(bil,l,ms,amount)
                        out=dict(plane_bm=b,post_bm=post,plane_bm_four=np.stack(ev.build(b,dose)['four']),post_bm_four=np.stack(ev.build(post,dose)['four']))
                    elif kind=='five':
                        bil=np.stack([cv2.cvtColor(q,cv2.COLOR_BayerRGGB2RGB) for q in r8])
                        out=dict(five=runtime.predict(deep,bil,l,ms,False))
                    elif kind=='dense':
                        out={}
                        for tier,factor in (('equal',.25),('extra',1.)):
                            out.update({tier+'_'+tag:v for tag,v in dense_outputs(ar[f'dense_{tier}_{l}'],l,ms,factor).items()})
                    else:
                        plain,aware=standalone(r8,l,ms)
                        out={tag:ev.output(net,plain if tag in ('plain','prior') else aware,l,ms,'rgb' if tag=='spatial' else 'video') for tag,net in nets.items()}
                        # An unmodified original compact RGB trained for the co-sited three-channel sensor.
                        ideal=to8(corrected(ar[f'ideal_rgb_{l}']));h=History();features=[]
                        for q in ideal:
                            ph=photon.filter_rgb_exact(q,l,ms);features.append(np.concatenate([q,ph,h.update(ph,dose)],2))
                        out['ideal_prior']=ev.output(nets['prior'],np.stack(features),l,ms,'video')
                    scores={}
                    for tag,rgb in out.items():
                        v=ev.photo_metrics(rgb,sharp)
                        gray=[cv2.cvtColor(q,cv2.COLOR_RGB2GRAY) for q in rgb]
                        v['tracks']=ev.previous.measure_trajectories(gray,gt,n)
                        scores[tag]=v
                    layers[l]=scores
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(dict(route=k,start=start,anchors=n,results=layers),allow_nan=False)+'\n');tmp.replace(dest)
            print(kind,k,start,flush=True)

if __name__=='__main__':
    kind=sys.argv[1]
    sel=json.loads((TRAIN/'selection.json').read_text());assert sel['compact'] in ('cfa','plain')
    keys=[v['clip_id'] for v in json.loads((HERE/'design.json').read_text())['clips']]
    if kind=='dense':
        keys=keys[::3]
    if kind=='bm':
        keys=keys[:15]
    cpus={'five':((4,6),(8,10)), 'dense':((18,),(19,)), 'bm':((22,),(23,)), 'small':((26,),(27,)), 'classical':((20,),(21,)), 'ideal':((24,),(25,))}[kind]
    with ProcessPoolExecutor(len(cpus)) as pool:
        list(pool.map(run,[(kind,keys[i::len(cpus)],cs) for i,cs in enumerate(cpus)]))
