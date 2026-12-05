from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
import numpy as np
import cv2
from experiment import HERE,ARCH,CORES,gray,luminance,gaussian,metrics,read,save
from analyze import stats

def lane(ix):
    out=[];os.sched_setaffinity(0,{CORES[ix]});cv2.setNumThreads(1)
    for k in list(range(1,31))[ix::3]:
        for w in (38,98):
            key=f'{k:04}-{w}'
            with np.load(ARCH/'images'/f'{key}.npz') as f:
                photon=f['photon'];ref=f['sharp'];noisy=f['noisy'];net=f['candidate']
            yh=np.stack([gray(v) for v in photon])
            vals={}
            for name in ('noisy','gaussian','median','bilateral','specialist','oracle_sharp'):
                buf=[]
                for i,(p,g) in enumerate(zip(photon,yh)):
                    if name=='noisy':rgb=noisy[i]
                    elif name=='gaussian':rgb=gaussian(p,1.)
                    elif name=='median':rgb=cv2.medianBlur(p,3)
                    elif name=='bilateral':rgb=cv2.bilateralFilter(p,7,12.,1.6,borderType=cv2.BORDER_REFLECT_101)
                    elif name=='specialist':rgb=net[i]
                    else:rgb=ref[i]
                    selected=luminance(rgb,g)
                    np.testing.assert_array_equal(gray(selected),g)
                    buf.append(selected)
                result=metrics(np.stack(buf),ref);base=metrics(photon,ref)
                vals[name]={m:result[m]-base[m] for m in ('psnr','crop8')}
            out.append(dict(k=k,w=w,v=vals))
    return out
def main():
    with ProcessPoolExecutor(3) as p:allrows=sum(list(p.map(lane,range(3))),[])
    results={}
    for name,subset in [('train',range(1,16)),('val',range(16,31))]:
        results[name]={}
        for m in allrows[0]['v']:
            results[name][m]={k:stats([np.mean([r['v'][m][k] for r in allrows if r['k']==i]) for i in subset]) for k in ('psnr','crop8')}
    save(HERE/'color-controls.json',dict(splits=results,windows=allrows,exact_uint8_grays_per_operator=720))
    print([(k,v['psnr']['mean']) for k,v in results['val'].items()])
if __name__=='__main__':main()
