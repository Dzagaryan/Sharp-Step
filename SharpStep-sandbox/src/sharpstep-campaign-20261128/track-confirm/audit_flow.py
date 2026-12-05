"""Recover executed forward LK coordinates and replay frozen scores from the saved RGB."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from build_stream import HERE,SPECS,STARTS,save_npz
from score_tracks import follow_tracks,grayscale

@contextmanager
def coordinates(buf):
    fn=cv2.calcOpticalFlowPyrLK
    calls=0
    def capture_call(*args,**kwargs):
        nonlocal calls
        result=fn(*args,**kwargs)
        if calls%2==0:
            buf.append(result[0][:,0].copy())
        calls+=1
        return result
    cv2.calcOpticalFlowPyrLK=capture_call
    try:
        yield
    finally:
        cv2.calcOpticalFlowPyrLK=fn


def audit(spec):
    key=spec['clip_id']
    with np.load(HERE/'observations'/f'{key}.npz') as z:
        obs_ids=z['frame_ids']
        methods={'sharp':z['sharp'],'raw':z['raw'],'noisy_raw':z['noisy']}
    with np.load(HERE/'outputs'/f'{key}.npz') as z:
        ids=z['frame_ids']
        for name in z.files:
            if name!='frame_ids':
                methods[name]=z[name]
    for start in STARTS:
        path=HERE/'points'/f'{key}-{start}.npz'
        truth=np.load(path)
        known=truth['reference_uv']
        if known.shape[1]==0:
            truth.close()
            continue
        payload={}
        for name,imgs in methods.items():
            fids=obs_ids if name in ('sharp','raw','noisy_raw') else ids
            seq=grayscale(imgs[np.arange(start,start+12)-start+np.flatnonzero(fids==start)[0]])
            forward=[]
            with coordinates(forward):
                held,err=follow_tracks(seq,known,2.)
            np.testing.assert_array_equal(held,truth[name+'_held'])
            np.testing.assert_array_equal(err,truth[name+'_error_native'])
            xy=np.full((12,known.shape[1],2),np.nan,'f4')
            xy[0]=known[0]
            xy[1:1+len(forward)]=forward
            xy[1:][~np.isfinite(err)]=np.nan
            computed=np.linalg.norm(xy[1:]-known[1:],axis=-1)
            np.testing.assert_allclose(computed,err,rtol=0,atol=1.e-6,equal_nan=True)
            payload[name]=xy
        truth.close()
        save_npz(HERE/'trajectories'/f'{key}-{start}.npz',payload)
    print('verified',key,flush=True)


if __name__=='__main__':
    for spec in SPECS:
        if len(sys.argv)==1 or spec['clip_id'] in sys.argv[1:]:
            audit(spec)
