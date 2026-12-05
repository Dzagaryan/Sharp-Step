"""Characterize the common detector and each real ISP independent of any mechanical outcome."""
from camera import *
import importlib.util
import json
from design import dump
sp=importlib.util.spec_from_file_location('detection',D.parent/'target-mount/tracked-vision/tracker.py')
dt=importlib.util.module_from_spec(sp);sp.loader.exec_module(dt)
def run():
    cv2.setNumThreads(1)
    rng=np.random.default_rng(3587941)
    tex=rng.uniform(.16,.44,size=(16,16,3)).astype('f4')
    scene=cv2.resize(rng.uniform(.045,.65,size=(27,48,3)).astype('f4'),(384,216),interpolation=cv2.INTER_CUBIC)
    scene[80:112,160:192]=cv2.resize(tex,(32,32))
    data=[sensor(scene,349741,f) for f in range(48)]
    ops={k:Tiny(k,50,20) for k in ('mhc','wiener','reg5edge')}
    for op in ops.values():decode(data[0],op,tex,dt.localize)
    measurements={k:[] for k in ops}
    for i,b in enumerate(data):
        for k in rng.permutation(list(ops)):
            _,_,_,_,_,im,total=decode(b,ops[k],tex,dt.localize)
            measurements[k].append([im,total])
    for op in ops.values():op.close()
    out={k:dict(n=len(v),isp_ms=np.quantile(v,[.5,.95,.99],axis=0)[:,0].tolist(),
                isp_detector_ms=np.quantile(v,[.5,.95,.99],axis=0)[:,1].tolist()) for k,v in measurements.items()}
    dump(D/'phases.json',out)
if __name__=='__main__':run()
