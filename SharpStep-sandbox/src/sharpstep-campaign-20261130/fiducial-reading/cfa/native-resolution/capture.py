"""Optical sample at each native RGGB location, before photon noise and ADC."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2,sys,os
HERE=Path(__file__).resolve().parent
FID=HERE.parent.parent
sys.path.insert(0,str(FID))
from paths import read,write
import render_tags as rt
from importlib.util import spec_from_file_location,module_from_spec
sp=spec_from_file_location('adc',HERE.parent/'capture.py');adc=module_from_spec(sp);sp.loader.exec_module(adc)


def image(cam,center,ms,boards,art):
    rt.LIB.set_boards(len(boards),boards.ctypes.data,art.ctypes.data)
    ts=rt.render.quadrature(np.array([center]),ms,48)[0][0]
    p,r=cam.poses(ts);p=np.ascontiguousarray((p-cam.origin)@cam.basis);r=np.ascontiguousarray(cam.basis.T@r)
    mat=np.zeros(len(p),'u1')
    def one(height,width,k):
        result=np.zeros((height,width,3),'f8')
        args=[k,p,r,cam.bounds,cam.boxes,cam.atlas,cam.atlas,mat,result]
        rt.LIB.add_group(0,height,height,width,len(p),cam.atlas.shape[1],*[a.ctypes.data for a in args])
        return result
    high=np.empty((432,768,3))
    for y,x,c in adc.SITES:
        k=cam.lens.copy();k[2:]+=[.25 if x==0 else -.25,.25 if y==0 else -.25]
        high[y::2,x::2]=one(216,384,k)
    def direct():
        k=cam.lens.copy()*2;k[2:]+=.5
        return one(432,768,k)
    return high,direct


def run(pair):
    i,spec=pair;os.sched_setaffinity(0,{(18,19,22,23)[i%4]});cv2.setNumThreads(1)
    key=spec['clip_id'];dest=HERE/'captures/dev'/key;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    gt=read(HERE.parent/'captures/dev'/key/'truth.json');cam=rt.scene(spec,'dev')
    pa,art,items=rt.boards(cam,spec,'dev',38);data={};checks=[]
    clock=cam.centers[np.arange(38,46)]
    with np.load(HERE.parent/'captures/dev'/key/'obs.npz') as z:old={l:z['raw'+str(l)] for l,ms in adc.LEVELS}
    for j,t in enumerate(clock):
        for l,ms in adc.LEVELS:
            h,fn=image(cam,t,ms,pa,art);dose=l*ms/8
            mean=h.reshape(216,2,384,2,3).mean((1,3))
            orig=adc.digitize(adc.sites(mean),dose,[spec['seed'],j+38,l,ms,168731])
            np.testing.assert_array_equal(orig,old[l][j])
            if j==0:
                x=fn();err=np.max(np.abs(x-h));np.testing.assert_allclose(x,h,atol=2e-6,rtol=0)
                spread=h.reshape(216,2,384,2,3).std((1,3)).mean(axis=2)
                mask=np.zeros(spread.shape,'u1')
                for target in gt[j]:
                    if not target['absent']:cv2.fillConvexPoly(mask,np.rint(target['corner']).astype('int32'),1)
                vals=spread[mask!=0]
                checks.append(dict(light=l,max_direct_error=float(err),avg_subray_sd=float(vals.mean()),p95_subray_sd=float(np.quantile(vals,.95)),
                                    fraction_nonidentical=float((vals>1e-5).mean()),same_ordinary_raw=True))
            measured=adc.sites(h)
            for name,mult in [('equal',.25),('extra',1.)]:
                u=adc.digitize(measured,dose*mult,[spec['seed'],j+38,l,ms,184991,int(mult*100)])
                data.setdefault(name+str(l),[]).append(u)
    destfile=dest/'raw.npz'
    np.savez(destfile,centers=clock,**{k:np.stack(v) for k,v in data.items()})
    write(dest/'complete.json',dict(clip=key,checks=checks));print(key,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:list(ex.map(run,enumerate(rt.specs('dev'))))
