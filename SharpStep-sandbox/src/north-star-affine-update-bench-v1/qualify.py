import os,hashlib
import numpy as np
import cv2
from data import H,Stock,dataset,write
from fast_tracker import PointTracker

def run(xy,gray,workers,affine):
    ref=Stock.PointTracker(gray[0],xy,affine);tested=PointTracker(gray[0],xy,affine,workers=workers)
    exact=0;labels={}
    try:
        for a,b in zip(ref.template,tested.template):
            if a is None:assert b is None
            else:np.testing.assert_array_equal(a,b)
        for i,img in enumerate(gray[1:]):
            a=ref.advance(img);b=tested.advance(img)
            for m,v in enumerate(a):np.testing.assert_array_equal(v,b[m],err_msg=f'frame={i} field={m}')
            np.testing.assert_array_equal(ref.linear,tested.linear)
            np.testing.assert_array_equal(ref.image,tested.image)
            for tag in a[2]:labels[str(tag)]=labels.get(str(tag),0)+1
            exact+=len(a[0])
    finally:tested.close()
    return exact,labels
if __name__=='__main__':
    os.sched_setaffinity(0,{24,26,28,31})
    cv2.setNumThreads(1);ds=dataset();out={}
    rng=np.random.default_rng(621802)
    extra=[dict(xy=np.empty((0,2),'f4'),gray=ds[0]['gray']),
           dict(xy=np.array([[1.,1.],[23.,29.],[60.1,76.2],[175.,99.]],'f4'),gray=[np.full_like(ds[0]['gray'][0],100)]*12),
           dict(xy=np.array([[4.,4.],[9.,10.],[11.,11.],[65.2,70.1]],'f4'),gray=ds[0]['gray'][:8]+[rng.integers(0,255,ds[0]['gray'][0].shape,dtype='u1')]*4)]
    for n in (1,2,4):
        rows=[]
        for x in ds:
            try:
                nr,labels=run(x['xy'],x['gray'],n,True)
            except Exception as e:
                raise RuntimeError((x['clip'],x['arm'],n)) from e
            rows.append(dict(clip=x['clip'],arm=x['arm'],n_targets=len(x['xy']),exact=nr,labels=labels))
        singleton=[run(x['xy'][:1],x['gray'],n,True)[0] for x in ds]
        challenges=[]
        for x in extra:
            for aff in [False,True]:
                a,b=run(x['xy'],x['gray'],n,aff);challenges.append(dict(exact=a,labels=b))
        out[str(n)]=dict(rows=rows,extra=challenges,singleton_steps=sum(singleton))
    write(H/'equality.json',out)
