import json
import numpy as np
import torch
from shared import *
import importlib.util
spec=importlib.util.spec_from_file_location('student_validation',HERE/'evaluate.py')
evaluation=importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)
point_ci=evaluation.point_ci
from inference import restore,load
def psnr(im,ref):
    return float(-10*np.log10(np.mean(np.square(im.astype('f8')-ref))/255**2))
def trail(g):
    return np.quantile(np.sqrt(np.square(g.astype('f4')-128).sum(axis=0)),.75)
@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    nets={m:load(HERE/'models'/f'{SEEDS[0]}-{m}.pt') for m in MODES}
    train=[];dist=[]
    for c in routes('train'):
        with np.load(AREA/'frames'/f'{c}.npz') as z,np.load(HERE/'cache'/f'{c}.npz') as cache:
            field=cache['gyro'];dist.extend(trail(g) for g in field)
            j=3;raw,ref=z['noisy'][j],z['sharp'][j]
            one={m:psnr(restore(net,raw,None if m=='rgb' else field[j]),ref) for m,net in nets.items()}
            one['teacher']=psnr(cache['teacher'][j],ref);train.append(one)
    cut=float(np.quantile(dist,2/3))
    pub=teacher()
    deltas={m:{change:[] for change in ('zero','shift')} for m in ('gyro','distilled','teacher')}
    cleanrows=[];strata={'ordinary':[],'strong':[]}
    for c in routes('validation'):
        fromval=read(HERE/'val-frames'/f'{c}.json')
        with np.load(AREA/'frames'/f'{c}.npz') as z,np.load(HERE/'cache'/f'{c}.npz') as cache:
            raw,ref=z['noisy'],z['sharp'];fields=cache['gyro']
        cv={m:{s:[] for s in ('zero','shift')} for m in deltas}
        for j,i in enumerate(IDS):
            frame=fromval[j];which='strong' if frame['trails_p75_px']>=cut else 'ordinary'
            strata[which].append({m:frame['methods'][m if m in ('teacher','photon','first_blind') else f'{SEEDS[0]}-{m}']['psnr'] for m in ('rgb','gyro','distilled','teacher','photon','first_blind')})
            for mode,a in [('zero',np.full_like(fields[j],128)),('shift',fields[(j+5)%len(fields)])]:
                xyz={'teacher':uint8(pub(published_tensors(raw[j:j+1],a[None])))[0]}
                for m in ('gyro','distilled'):xyz[m]=restore(nets[m],raw[j],a)
                for m,img in xyz.items():
                    true=frame['methods']['teacher' if m=='teacher' else f'{SEEDS[0]}-{m}']['psnr']
                    cv[m][mode].append(true-psnr(img,ref[j]))
        cleanrows.append(cv)
        for m in cv:
            for mode in cv[m]:deltas[m][mode].append(float(np.mean(cv[m][mode])))
    out=dict(seed=SEEDS[0],train_fixed_frame_52={k:float(np.mean([r[k] for r in train])) for k in train[0]},
       thresholds=dict(blur_trail_p75_train_tertile_px=cut),strata={label:dict(frames=len(rows),means={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}) if rows else dict(frames=0) for label,rows in strata.items()},
       correct_minus_counterfactual_db={m:{name:point_ci(a) for name,a in modes.items()} for m,modes in deltas.items()},
       frame_deltas=cleanrows)
    save(HERE/'diagnostics.json',out)
if __name__=='__main__':run()
