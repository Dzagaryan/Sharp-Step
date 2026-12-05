"""Integrate linear radiance over both the pixel area and the GS exposure."""
from pathlib import Path
import sys
import cv2
import numpy as np
from evaluate_windows import HERE, RGB, TRACK, ClearedScene, pixel_integrated
sys.path.insert(0,str(TRACK))
from build_stream import IDS, SPECS, quadrature, save_npz, to_uint8
from render import write_json
DST=HERE/'matched-aperture'


class SpatialIntegrator:
    def __init__(self,camera,factor):
        self.cam=camera
        self.n=factor
        self.w=384*factor
        self.h=216*factor
        self.lens=np.array([276.*factor,276.*factor,192.*factor-.5,108.*factor-.5])
        self.rgb=np.empty((self.h,self.w,3),'f4')
        self.depth=np.empty((self.h,self.w),'f4')
        self.ids=np.empty((self.h,self.w),'u1')

    def frame(self,p,r):
        cam=self.cam
        local=np.ascontiguousarray(cam.basis.T@(p-cam.origin))
        orient=np.ascontiguousarray(cam.basis.T@r)
        cam.call(self.h,self.w,self.lens.ctypes.data,local.ctypes.data,orient.ctypes.data,
                 cam.bounds.ctypes.data,cam.boxes.ctypes.data,cam.atlas.ctypes.data,cam.atlas.shape[1],
                 self.rgb.ctypes.data,self.depth.ctypes.data,self.ids.ctypes.data)
        return self.rgb.reshape(216,self.n,384,self.n,3).mean((1,3),dtype='f8')


def capture(spec):
    c=spec['clip_id']
    dest=DST/'observations'/f'{c}.npz'
    if dest.exists():
        return
    cam=ClearedScene(RGB/'motion'/f'{c}.npz',spec['scene_seed'],True)
    refs=cam.centers[IDS]
    xyz,rot=cam.poses(refs)
    ts,weights=quadrature(refs,20,48)
    renderer=SpatialIntegrator(cam,2)
    bank=dict(sharp=[],raw=[],noisy=[])
    tests={}
    for j,i in enumerate(IDS):
        sr=renderer.frame(xyz[j],rot[j])
        sharp=to_uint8(sr)
        tx,tr=cam.poses(ts[j])
        acc=np.zeros_like(sr)
        for p,r,w in zip(tx,tr,weights):
            acc+=renderer.frame(p,r)*w
        if i==69:
            slow=pixel_integrated(cam,xyz[j:j+1],rot[j:j+1])[0]
            np.testing.assert_array_equal(sharp,slow)
            prior_s=sr
            prior_r=acc
            for n in (4,8):
                more=SpatialIntegrator(cam,n)
                test_s=more.frame(xyz[j],rot[j])
                test_r=np.zeros_like(test_s)
                for p,r,w in zip(tx,tr,weights):
                    test_r+=more.frame(p,r)*w
                tests[str(n)]=dict(sharp_rmse_8bit=float(np.sqrt(np.mean((prior_s-test_s)**2))*255),
                                   raw_rmse_8bit=float(np.sqrt(np.mean((prior_r-test_r)**2))*255))
                prior_s,prior_r=test_s,test_r
        rng=np.random.default_rng([921122,spec['seed'],int(i)])
        bank['sharp'].append(sharp)
        bank['raw'].append(to_uint8(acc))
        bank['noisy'].append(to_uint8((rng.poisson(2500*acc)+rng.normal(0,3,acc.shape))/2500))
    save_npz(dest,dict(frame_ids=IDS,**{k:np.stack(a) for k,a in bank.items()}))
    write_json(DST/'convergence'/f'{c}.json',tests)
    print('captured',c,flush=True)


if __name__=='__main__':
    for spec in SPECS:
        if len(sys.argv)==1 or spec['clip_id'] in sys.argv[1:]:
            capture(spec)
