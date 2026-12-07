"""Separate acquisition noise from forward-model mismatch in the stopped, local coefficient solver."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from choice_cache import ROOT as BANK, SEED
from choice_cohorts import mapping
from choice_train import Samples
from convergence_validation import compare
from crossed_exposures import setup, reference
from data import noisy, read
from frame_adaptation import BLOCK,COUNT,SCALE,FrameAdaptation
from frame_adaptation_study import ROOT as PREVIOUS
from local_shutter import FINE,Optics,expand,fine_update
from local_shutter_study import ROOT as LOCAL,ORIGINAL
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE,save_json,write_rows
import clearance

ROOT=HERE/'shutter-noise'
METHOD='local_independent'


def register():
    deps=(HERE/'shutter_noise.py',ROOT/'protocol.txt',HERE/'crossed_exposures.py',HERE/'exposure_sampling.py',
          LOCAL/'observation/gains.csv',HERE/'local_shutter.py',BANK/'cache/validation/frames.csv',
          HERE/'maneuvers/routes.json')
    hashes={str(p.relative_to(HERE)):digest(p) for p in deps}
    for model,loc in [(ORIGINAL,PREVIOUS),(METHOD,LOCAL)]:
        for arm in ('rgb','full'):
            f=loc/'fits'/f'{model}-{arm}-{SEED}'/'best.pt'
            hashes[str(f.relative_to(HERE))]=digest(f)
    old=ROOT/'design.json'
    if old.exists() and read(old)!=hashes:
        raise ValueError('Noise experiment changed')
    if not old.exists():
        save_json(old,hashes)


def capture(item):
    route,frames=item
    sub=ROOT/'clean'/route['key']
    cert=sub/'frames.csv'
    if cert.exists():
        return
    sub.mkdir(parents=True,exist_ok=True)
    import cv2
    cv2.setNumThreads(1)
    trajectory,times,_,_,view=setup(route)
    recorded=reference(route)[0]
    temp=sub/'exposure.partial.npy'
    values=np.lib.format.open_memmap(temp,mode='w+',dtype='f4',shape=(len(frames),216,384,3))
    certs=[]
    for i,k in enumerate(frames):
        ts,_=clearance.imaging.render.quadrature(times[k:k+1],20,48)
        clean=clearance.imaging.kernel(view,*trajectory(ts[0]))
        replay=noisy(clean,route['scene'],k)
        np.testing.assert_array_equal(replay,recorded[k])
        values[i]=clean
        certs.append(dict(family=route['family'],route=route['key'],frame=k,ordinal=i,
                         max_rgb8_replay_error=int(np.abs(replay.astype('i2')-recorded[k]).max())))
    values.flush()
    del values
    temp.replace(sub/'exposure.npy')
    write_rows(cert,certs)
    print(route['key'],len(frames),'native inputs reproduced',flush=True)


def acquire():
    rec=rows(BANK/'cache/validation/frames.csv')
    specs=read(HERE/'maneuvers/routes.json')
    keys=sorted({r['route'] for r in rec})
    cases=[(r,sorted(int(v['frame']) for v in rec if v['route']==r['key'])) for r in specs if r['key'] in keys]
    if len(cases)!=12 or sum(len(k) for _,k in cases)!=1155:
        raise ValueError('Incomplete strong cohort')
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn')) as workers:
        list(workers.map(capture,cases))
    return {k:(np.load(ROOT/'clean'/k/'exposure.npy',mmap_mode='r'),
               {int(r['frame']):int(r['ordinal']) for r in rows(ROOT/'clean'/k/'frames.csv')}) for k in keys}


@torch.inference_mode()
def measure(data,clean,arm,model,expected,matched_ref):
    result=[]
    for off in range(0,len(data.keys),3):
        ks=data.keys[off:off+3]
        packet,anchor,target=data.batch([(*key,0,0) for key in ks],arm)
        meta=data.metadata(ks)
        sensor_clean=torch.as_tensor(np.asarray([clean[r['route']][0][clean[r['route']][1][r['frame']]] for r in meta]),
                                     device=anchor.device).permute(0,3,1,2)
        context=model.features(packet,anchor)
        state=context.mixed()
        b,_,h,w=anchor.shape
        fields=.18*model.image_fields(state).tanh()
        q=F.avg_pool2d(model.parameters_map(state),BLOCK//SCALE)
        prior,gains,scales,trust,ridge=q.split([COUNT,COUNT,2,1,1],1)
        optics=Optics(packet,context,scales,trust)
        blurred=optics.apply(torch.cat((anchor,fields),1))
        matched=optics.apply(target)
        noise=packet[0]-sensor_clean
        base=expand(prior.tanh(),BLOCK//FINE)
        gate=expand(gains.tanh(),BLOCK//FINE)
        penalty=expand(.0001+.0018*ridge.sigmoid(),BLOCK//FINE)
        for tag,observation in [('real',packet[0]),('clean',sensor_clean),('matched_noise',matched+noise),('matched',matched)]:
            weights=fine_update(observation-blurred[:,:3],blurred[:,3:],base,penalty)
            coeff=base+gate*2*((weights-base)/2).tanh()
            image=(anchor+(fields.reshape(b,COUNT,3,h,w)*expand(coeff,FINE)[:,:,None]).sum(1)).clamp(0,1)
            err=(image.mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3))
            for r,e in zip(meta,err.tolist(),strict=True):
                key=(r['family'],r['route'],str(r['frame']))
                if tag=='real':
                    np.testing.assert_allclose(e,expected[key],atol=1.e-8,rtol=0)
                if tag=='matched' and matched_ref is not None:
                    np.testing.assert_allclose(e,matched_ref[key],atol=1.e-8,rtol=0)
                r[tag]=e
        for r,n,geom in zip(meta,(noise*255).double().square().mean((1,2,3)).tolist(),
                            ((sensor_clean-matched)*255).double().square().mean((1,2,3)).tolist(),strict=True):
            result.append(dict(**r,acquisition_noise_mse=n,clean_forward_mismatch_mse=geom))
    return result


def summarize(records,arm,model):
    tags=('real','clean','matched_noise','matched')
    key={s:mapping(records,s) for s in tags}
    fam=sorted({k[0] for k in key['real']})
    means=np.array([[np.mean([v for k,v in key[s].items() if k[0]==f]) for s in tags] for f in fam])
    def effects(v):
        raw,clean,noisy,matched=np.moveaxis(v,-1,0)
        noise=.5*((raw-clean)+(noisy-matched))
        geom=.5*((raw-noisy)+(clean-matched))
        np.testing.assert_allclose(noise+geom,raw-matched,atol=1.e-12,rtol=0)
        return 100*np.stack((raw-clean,noisy-matched,raw-noisy,clean-matched,noise,geom,raw-matched),axis=-1)/raw[...,None]
    names=('noise_on_real','noise_on_matched','optics_with_noise','optics_clean','noise_average','optics_average','total')
    vals=effects(means.mean(0))
    draws=np.random.default_rng(126206).integers(len(fam),size=(20000,len(fam)))
    lo,hi=np.quantile(effects(means[draws].mean(1)),(.025,.975),axis=0)
    return [dict(model=model,arm=arm,effect=k,frames=len(records),families=len(fam),
                 mse_real=means[:,0].mean(),gain=v,low=l,high=h) for k,v,l,h in zip(names,vals,lo,hi,strict=True)]


def main():
    register()
    cache=acquire()
    configure()
    data=Samples('validation')
    effects=[]
    for name in (ORIGINAL,METHOD):
        for arm in ('full','rgb'):
            root=PREVIOUS if name==ORIGINAL else LOCAL
            f=ROOT/name/(arm+'.csv')
            if not f.exists():
                net=FrameAdaptation(ORIGINAL).cuda().eval()
                net.load_state_dict(torch.load(root/'fits'/f'{name}-{arm}-{SEED}'/'best.pt',weights_only=True))
                gold=LOCAL/('transfer' if name==ORIGINAL else 'scores')/METHOD/(arm+'.csv')
                expected=mapping([r for r in rows(gold) if r['condition']=='native'],'mse')
                matched_ref=None
                if name==ORIGINAL:
                    matched_ref=mapping([r for r in rows(LOCAL/'observation'/(arm+'-frames.csv')) if r['mode']==METHOD],'matched')
                write_rows(f,measure(data,cache,arm,net,expected,matched_ref))
            effects.extend(summarize(rows(f),arm,name))
            write_rows(ROOT/'effects.csv',effects)
            print(name,arm,'verified',flush=True)
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()

