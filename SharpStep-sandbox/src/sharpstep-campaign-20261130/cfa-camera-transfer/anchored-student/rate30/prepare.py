"""One continuous source per recording, preserving original exposure centers."""
from pathlib import Path
import importlib.util
import json
import sys
import tarfile
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2]
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main(name):
    cv2.setNumThreads(1)
    out=HERE/'arrays';out.mkdir(exist_ok=True);p=out/(name+'.npz')
    if p.is_file():return
    if name.startswith('grand-'):
        sys.path.insert(0,str(HERE.parent))
        from bank import source
        design=json.loads((HERE.parents[1]/'design.json').read_text())
        profile=name.split('-')[1];m=sorted(design['folds']['holdout' if profile=='train' else 'train'])[0]
        X,Y,meta=source.geometry(m);ids=np.arange(320,416);serial=sorted(k for f in design['folds'].values() for k in f).index(m)
        with tarfile.open(source.acq.CACHE/m/'hdr_frames.tar') as arc:
            signal=np.concatenate([source.signal(arc,s,X,Y) for s in range(320,416,12)])
        raw=[]
        for i,clean in zip(ids,signal):
            site=source.acq.mosaic(clean);dose=125
            rng=np.random.default_rng([6041477,serial,int(i),50]);measured=(rng.poisson(site*dose)+rng.normal(0,3,size=site.shape))/dose
            raw.append(np.rint(128+3840*measured).clip(0,4095).astype('u2'))
        sharp=source.acq.to8(signal*255);ts=meta['timestamp'][ids]-meta['timestamp'][0]
        assert np.max(abs(np.diff(ts)-.1))<.002 and np.all(np.diff(meta['sequence_id'][ids])==1)
        checked=0
    else:
        root=BASE/'cfa-independent';key=name.split('-')[-1];cfg=next(x for x in json.loads((root/'design.json').read_text())['clips'] if x['clip_id']==key);profile='train';m=key
        b=module('rate30_native_cfa_render',root/'capture.py');r=b.ref;o=b.opt
        cam=r.Renderer(root/'motion'/(key+'.npz'),cfg['scene_seed'],True)
        (HERE/'geometry').mkdir(exist_ok=True);r.area.HERE=HERE;r.area.correct(cam,key);cam.call=o.fast_sharp()
        assert json.loads((root/'geometry'/f'{key}.json').read_text())==json.loads((HERE/'geometry'/f'{key}.json').read_text())
        ids=np.arange(38,min(134,len(cam.centers)));ts=cam.centers[ids];raw=[];sharp=[]
        for i,t in zip(ids,ts):
            sharp.append(r.to_uint8(o.integrated(cam,cam.poses,t,0)))
            field=o.integrated(cam,cam.poses,t,20)
            seed=np.random.SeedSequence([cfg['seed'],int(i),50,20,9284]).spawn(3)[0]
            full=b.charge_adc(field,125,np.random.default_rng(seed));mos=np.empty(field.shape[:2],'u2')
            for y,x,c in b.SITES:mos[y::2,x::2]=full[y::2,x::2,c]
            raw.append(mos)
        raw=np.stack(raw);sharp=np.stack(sharp);checked=0
        for start in [38,98]:
            with np.load(root/'images'/key/f'{start}.npz') as ar:
                sl=slice(start-38,start-38+12)
                assert np.array_equal(ar['raw_50'],raw[sl]) and np.array_equal(ar['sharp'],sharp[sl]);checked+=12
        assert np.max(abs(np.diff(ts)-1/30))<1e-8
    temp=p.with_suffix('.tmp.npz');np.savez(temp,raw=raw,sharp=sharp,centers=ts,ids=ids,profile=profile,origin=m);temp.replace(p)
    print(name,len(ids),ts[0],ts[-1],checked,flush=True)
if __name__=='__main__':main(sys.argv[1])
