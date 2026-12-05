"""Apply the same 30 frozen finite-schedule LK scorings to new TRAIN windows."""
import sys
import numpy as np
from shared import HERE,RUNS,STAND,COLS,MASKS,read,save,features
sys.path[:0]=[str(RUNS/'north-star-window-bound-v1'),str(STAND/'restoration'),str(STAND)]
from bound import masks,scores
from evaluate_feature_tracks import grayscale,reference_tracks,follow_tracks
assert masks()==MASKS

ROOT=RUNS/'north-star-window-train-v1'

def one(spec):
    key=spec['clip']
    with np.load(ROOT/'cases'/(key+'.npz')) as z:
        ids=z['frame_id'];ts=z['center_s']
        np.testing.assert_array_equal(ids,spec['frame_id'])
        np.testing.assert_allclose(ts,spec['center_s'],rtol=0,atol=1e-9)
        gt=z['sharp'];sg=grayscale(gt)
        truth,count,_=reference_tracks(sg[0],z['depth'],z['position'],z['rotation'],max_depth=1.)
        eligible=follow_tracks(sg,truth,2.)[0][-1] if truth.shape[1] else np.empty(0,bool)
        finite={};refs={}
        for typ in ('raw','photon'):
            frames=[z[typ+str(ms)] for ms in (2,8)]
            grey=[grayscale(x) for x in frames]; photo=[]
            for seq in frames:
                err=(seq.astype('f4')-gt)**2
                photo.append(np.stack([10*np.log10(255**2/k.mean(axis=(1,2,3),dtype='f8')) for k in (err,err[:,8:-8,8:-8])],axis=1))
            photo=np.asarray(photo)
            if typ=='photon':
                finite={m:scores(grey,truth,eligible,photo,m) for m in MASKS}
                for bit,ms in enumerate((2,8)):refs[typ+str(ms)]=finite[str(bit)*12]
            else:
                for bit,ms in enumerate((2,8)):refs[typ+str(ms)]=scores(grey,truth,eligible,photo,str(bit)*12)
    obs=features(RUNS/'go2-gs-corpus-v1'/'motion'/(key+'.npz'),ts[0])
    return dict(case=key,group=key,first_frame=int(ids[0]),features=obs,detected=int(count),geometric=int(truth.shape[1]),eligible=int(eligible.sum()),finite=finite,reference=refs)


if __name__=='__main__':
    index=int(sys.argv[1]);cases=read(ROOT/'design.json')['cases']
    (HERE/'train-scores').mkdir(exist_ok=True)
    assert len(cases)==40
    for spec in cases[index::2]:
        path=ROOT/'cases'/(spec['clip']+'.npz')
        from time import sleep
        while not path.is_file():sleep(1)
        save(HERE/'train-scores'/(spec['clip']+'.json'),one(spec))
