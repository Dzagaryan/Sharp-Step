from geometry_measured import *
import json
rng=np.random.default_rng(433543)
q=rng.random((H,W),dtype='f4')*255
q=cv2.GaussianBlur(q,(5,5),.75).clip(0,255).astype('u1')
t=np.arange(4,dtype=float);rot=np.repeat(np.eye(3)[None],4,axis=0);p=np.zeros((4,3));p[:,1]=t*.04
z=2.;imgs=[warp(q,GRID-np.array([276*b[1]/z,0.],'f4')) for b in p]
inv,conf=depth_sweep(imgs,(p,rot));interior=(slice(12,-12),slice(24,-24));m,_=project_coords((p,rot),0,1,1./z)
d=float(np.median(inv[-1][interior]));e=float(np.abs(inv[-1][interior]-1./z).mean())
np.testing.assert_allclose(m[100,200]-GRID[100,200],[5.52,0],atol=2e-5)
assert e<.14,(e,d);assert np.all(inv[0]==.25)
zero,_=depth_sweep(imgs,(np.zeros_like(p),rot));assert np.all(zero[-1]==.25)
tw,_=project_coords((p,rot),1,0,1./z)
cycle=float(np.linalg.norm(compound(m,tw)-GRID,axis=2)[interior].mean())
assert cycle<5e-5
obs=dict(source_to_next_px=(m[100,200]-GRID[100,200]).tolist(),true_inv=.5,estimated_median_inv=d,inv_mae=e,fb_resid=cycle,invalid_baseline_fallback=True,median_confidence=float(np.median(conf[-1][interior])))
(D/'mapping-check.json').write_text(json.dumps(obs,indent=1)+'\n')
