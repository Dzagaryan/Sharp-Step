"""Повтор исходным интегратором и независимым генератором шума на заранее равномерных кадрах."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from optics import ROOT,D,load,render,write
def score():
    out={}
    for route in D['clips']:
        k=route['clip_id'];base=ROOT/'images'/k
        if not (base/'complete.json').exists():continue
        z,pose=load(k);c=(np.arange(150)+.5)/30;p,q=pose(c[:1]);view=render.Renderer.from_pose(p[0],q[0],route['scene_seed'],True)
        view.poses=pose
        with np.load(base/'frame-clock.npz') as clock:
            for ms in [8,20]:
                offsets=(np.arange(48)+.5)/48-.5;times=c[:,None]+(offsets*ms/1000)[None,:]
                np.testing.assert_allclose(clock['sub'+str(ms)],times,rtol=0,atol=1e-12);np.testing.assert_array_equal(clock['frame_id'],np.arange(150))
        for i in (0,74,149):
            pos,rot=pose(c[[i]]);view.paint(pos[0],rot[0]);sharp=view.linear.astype('f8')
            orig=np.load(base/'sharp.npy',mmap_mode='r');np.testing.assert_array_equal(render.to_uint8(sharp),orig[i])
            for ms in (8,20):
                times,weights=render.quadrature(c[[i]],ms,48)
                baseline,samples,_=view.integrate(times[0],weights,witness=True)
                saved=np.load(base/('clean'+str(ms)+'.npy'),mmap_mode='r');np.testing.assert_array_equal(baseline,saved[i])
                X=np.stack(samples).astype('f8');linear=X.mean(axis=0);budget=1000*ms/8
                for typ,Y in [('raw',linear),('sharpnoise',sharp)]:
                    im=np.empty(sharp.shape,'u1')
                    for it,rows in enumerate(np.array_split(np.arange(216),6)):
                        b,e=int(rows[0]),int(rows[-1]+1)
                        key=[289612,route['scene_seed'],i,1000,ms,it]
                        err=np.random.default_rng(np.random.SeedSequence(key+[0])).normal(0,3,(e-b,384,3))
                        photons=np.random.default_rng(np.random.SeedSequence(key+[1])).poisson(Y[b:e]*budget)
                        im[b:e]=np.rint(np.clip((photons+err)/budget,0,1)*255)
                    saved=np.load(base/(typ+str(ms)+'.npy'),mmap_mode='r');np.testing.assert_array_equal(im,saved[i])
        out[k]=dict(frames=[0,74,149],exposures=[8,20],checks=['sharp','original clean integration','independent shot+read raw','matched instant shot+read'])
    write(ROOT/'audit.json',out)
if __name__=='__main__':score()
