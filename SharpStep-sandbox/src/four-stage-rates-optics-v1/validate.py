"""Stationary-camera identity and exposure-integration convergence across all ten routes."""
from concurrent.futures import ProcessPoolExecutor
import ctypes
import hashlib
import json
import numpy as np
from acquisition import HERE, ROW, TILE, H, W, source, to_uint8


def replay(view, t, exposure, n, freeze=False):
    ts=t+ROW[None]+exposure/1000*((np.arange(n)[:,None]+.5)/n-.5)
    if freeze:ts[:]=t
    p,r=view.poses(ts.ravel())
    loc=np.ascontiguousarray((p-view.origin)@view.basis)
    orient=np.ascontiguousarray(view.basis.T@r)
    buf=np.empty((H,W,3),'f4')
    so=ctypes.CDLL(str(HERE/"rs.so"));c=so.integrate_rows
    c.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6+[ctypes.c_int,ctypes.c_void_p]
    c.restype=None
    c(n,H,W,*[v.ctypes.data for v in (view.lens,loc,orient,view.bounds,view.boxes,view.atlas)],TILE,buf.ctypes.data)
    return buf


def check(route):
    view=source(route);t=view.centers[36]
    p,r=view.poses(np.array([t]));view.paint(p[0],r[0])
    static=np.abs(replay(view,t,20,16,True)-view.linear)
    assert static.max() < 3.e-7
    rows=[]
    with np.load(HERE/"acquisitions"/f"{route}.npz") as z:
        saved={k:z[k] for k in ("raw8","raw20","frame_id","rowsharp")}
    for k in (0,12,23):
        idx=int(saved["frame_id"][k]);t=view.centers[idx]
        np.testing.assert_array_equal(to_uint8(replay(view,t,0,1)),saved["rowsharp"][k])
        for ms in (8,20):
            base=replay(view,t,ms,16);ref=replay(view,t,ms,64)
            err=255*np.abs(base-ref)
            rows.append({"frame":idx,"exposure_ms":ms,"mean_abs_8bit":float(err.mean()),
                         "p99_abs_8bit":float(np.quantile(err,.99)),"max_abs_8bit":float(err.max())})
            rng=np.random.default_rng(np.random.SeedSequence([11093,route,idx,ms]))
            dose=1000.*ms/8.
            noise=to_uint8((rng.poisson(base*dose)+rng.normal(0,3,base.shape))/dose)
            np.testing.assert_array_equal(noise,saved["raw"+str(ms)][k])
    return route,dict(static_max_linear=float(static.max()),checks=rows)


if __name__=="__main__":
    with ProcessPoolExecutor(5) as p:checks=dict(p.map(check,range(51,61)))
    (HERE/"validation.json").write_text(json.dumps(checks,indent=2)+"\n")
