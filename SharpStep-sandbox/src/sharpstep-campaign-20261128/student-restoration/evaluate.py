"""All paired student evaluation and the interleaved CPU benchmark on old VAL routes."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
from skimage.metrics import structural_similarity
import torch
from shared import *
from inference import restore,load
# The archived baseline imports restoration/model.py by the unqualified name
# 'model'. Student is already bound in shared and inference; free this name.
local_student_module=sys.modules.pop('model')
assert Path(local_student_module.__file__).resolve()==HERE/'model.py'
sys.modules['sharpstep_compact_student']=local_student_module
sys.path.insert(0,str(CAMP/'photon-first'))
from experiment_noise import ex,load_model,mix

def metric(im,ref):
    sq=np.square(im.astype('f8')-ref)
    db=lambda v: -10*np.log10(max(float(v.mean()),1.e-12)/255**2)
    return dict(psnr=db(sq),crop8=db(sq[8:-8,8:-8]),ssim=float(structural_similarity(im,ref,channel_axis=2,data_range=255)),
                mse=float(sq.mean()))
def point_ci(arr):
    arr=np.asarray(arr,dtype='f8');m=arr.mean()
    ci=student_t.ppf(.975,len(arr)-1)*arr.std(ddof=1)/np.sqrt(len(arr))
    return dict(mean=float(m),ci=[float(m-ci),float(m+ci)],positive=int((arr>0).sum()),by_route=arr.tolist())
def db_from_mse(a):return -10*np.log10(max(float(np.mean(a)),1e-12)/255**2)
def decode_blind(net,img):
    ph=photon(img)
    out=ex.restore(net,ph,np.zeros((5,6),dtype='f4'),.02)
    return mix(ph,out,.5)
def stats(results):
    per_route={}
    for clip,rows in results.items():
        methods={}
        for name in rows[0]['methods']:
            met=[r['methods'][name] for r in rows]
            methods[name]={k:float(np.mean([v[k] for v in met])) for k in ('psnr','crop8','ssim','mse')}
            methods[name]['pooled_psnr']=db_from_mse([v['mse'] for v in met])
        for mode in MODES:
            methods[mode]={key:float(np.mean([methods[f'{s}-{mode}'][key] for s in SEEDS]))
                           for key in methods[f'{SEEDS[0]}-{mode}']}
        per_route[clip]=methods
    methods=next(iter(per_route.values()))
    avg={m:{k:float(np.mean([r[m][k] for r in per_route.values()])) for k in methods[m]} for m in methods}
    controls=('raw','photon','first_blind','teacher','rgb','gyro')
    comparisons={}
    for m in (*MODES,*[f'{s}-{mode}' for mode in MODES for s in SEEDS]):
        comparisons[m]={b:{metric:point_ci([r[m][metric]-r[b][metric] for r in per_route.values()])
                          for metric in ('psnr','pooled_psnr','crop8','ssim')} for b in controls if b!=m}
    return dict(means=avg,contrasts=comparisons,per_route=per_route)
@torch.inference_mode()
def main(threads):
    torch.set_num_threads(threads)
    models={f'{s}-{m}':load(HERE/'models'/f'{s}-{m}.pt') for s in SEEDS for m in MODES}
    blind=load_model(CAMP/'photon-first/first_blind.pt')
    rows={};samples=[];byphase=[];allin={}
    dest=HERE/'val-frames';dest.mkdir(exist_ok=True)
    for k in routes('validation'):
        path=dest/f'{k}.json'
        with np.load(AREA/'frames'/f'{k}.npz') as z,np.load(HERE/'cache'/f'{k}.npz') as c:
            raw,ref=z['noisy'],z['sharp']
            assert fingerprint(raw)==str(c['noisy_sha']) and fingerprint(ref)==str(c['sharp_sha'])
            ph,teacher_rgb,guide=c['photon'],c['teacher'],c['gyro']
        samples.append((raw[3],guide[3],teacher_rgb[3],k))
        if path.is_file():rows[k]=read(path);continue
        rr=[]
        for j,i in enumerate(IDS):
            outs=dict(raw=raw[j],photon=ph[j],first_blind=decode_blind(blind,raw[j]),teacher=teacher_rgb[j])
            for tag,net in models.items():
                outs[tag]=restore(net,raw[j],None if tag.endswith('-rgb') else guide[j])
            proper={m:metric(img,ref[j]) for m,img in outs.items()}
            gyro=(guide[j].astype('f4')-128)
            e=np.sqrt(np.square(gyro).sum(axis=0))
            rr.append(dict(frame=int(i),methods=proper,trails_p75_px=float(np.quantile(e,.75)),
                teacher_pixel_mae={m:float(np.abs(img.astype('i2')-teacher_rgb[j]).mean()) for m,img in outs.items() if m!='teacher'}))
        save(path,rr);rows[k]=rr
    summary=stats(rows)
    save(HERE/'validation.json',summary)
    # All paths get matching known inputs, return a complete 384×216 uint8 image, and include pre/postprocess.
    pub=teacher()
    paths={'raw':lambda x,g:x,'photon':lambda x,g:photon(x),'first_blind':lambda x,g:decode_blind(blind,x),
           'teacher':lambda x,g:uint8(pub(published_tensors(x[None],g[None])))[0]}
    for m in MODES:
        net=models[f'{SEEDS[0]}-{m}']
        paths[m]=lambda x,g,net=net,m=m:restore(net,x,None if m=='rgb' else g)
    for name,decode in paths.items():
        for x,g,tp,k in samples[:4]:
            out=decode(x,g)
            if name=='teacher':np.testing.assert_array_equal(out,tp)
    timings={m:[] for m in paths if m!='raw'};guide_time=[]
    rng=np.random.default_rng(71200)
    # 50 frames per method, balanced randomized order; process has fixed affinity.
    for repeat in range(5):
        for j in rng.permutation(len(samples)):
            x,g,tp,key=samples[j]
            rec=record(key)
            one=dict(rec,reference_s=rec['reference_s'][3:4],gs_ready=rec['gs_ready'][3:4])
            st=time.perf_counter_ns();fg=field(one)[0];guide_time.append((time.perf_counter_ns()-st)/1e6)
            np.testing.assert_array_equal(g,fg)
            for name in rng.permutation(list(timings)):
                start=time.perf_counter_ns();out=paths[name](x,g)
                elapsed=(time.perf_counter_ns()-start)/1e6
                assert out.shape==(H,W,3) and out.dtype==np.uint8
                timings[name].append(dict(window=repeat,route=key,ms=elapsed,with_guide_ms=elapsed+guide_time[-1] if name in ('teacher','gyro','distilled') else elapsed))
    timed={}
    for m,values in timings.items():
        vals=[v['ms'] for v in values];total=[v['with_guide_ms'] for v in values]
        timed[m]=dict(p50_ms=float(np.median(vals)),p95_ms=float(np.quantile(vals,.95)),field_inclusive_sum_p50_ms=float(np.median(total)),
                      field_inclusive_sum_p95_ms=float(np.quantile(total,.95)))
    # Actual sequential service on this CPU, given already delivered telemetry and raw RGB.
    end_to_end={m:[] for m in ('teacher','gyro','distilled','rgb','photon')}
    for repeat in range(2):
        for j in rng.permutation(len(samples)):
            x,g,tp,key=samples[j]
            rr=record(key)
            one=dict(rr,reference_s=rr['reference_s'][3:4],gs_ready=rr['gs_ready'][3:4])
            for m in rng.permutation(list(end_to_end)):
                start=time.perf_counter_ns()
                gg=field(one)[0] if m in ('teacher','distilled','gyro') else None
                out=paths[m](x,gg)
                elapsed=(time.perf_counter_ns()-start)/1e6
                assert out.shape==(H,W,3)
                end_to_end[m].append(elapsed)
    for m,values in end_to_end.items():
        timed[m]['actual_sensor_to_rgb_p50_ms']=float(np.median(values))
        timed[m]['actual_sensor_to_rgb_p95_ms']=float(np.quantile(values,.95))
    for m in timed:timed[m]['speedup_vs_teacher']=timed['teacher']['p50_ms']/timed[m]['p50_ms']
    save(HERE/'timing.json',dict(threads=threads,affinity=sorted(os.sched_getaffinity(0)),n=50,order_seed=71200,device='CPU',
         params_student=sum(p.numel() for p in models[f'{SEEDS[0]}-gyro'].parameters()),params_teacher=sum(p.numel() for p in pub.parameters()),
         params_firstblind=sum(p.numel() for p in blind.parameters()),field_p50_ms=float(np.median(guide_time)),
         field_p95_ms=float(np.quantile(guide_time,.95)),methods=timed,raw=timings,actual_sensor_to_rgb_ms=end_to_end))
    print(json.dumps(dict(means=summary['means'],timing=timed),indent=1))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=3);main(p.parse_args().threads)
