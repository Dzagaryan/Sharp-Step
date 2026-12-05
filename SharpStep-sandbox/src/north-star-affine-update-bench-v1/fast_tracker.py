"""Same causal local affine tracker, with batched bookkeeping and independent ECC workers."""
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from itertools import chain

import cv2
import numpy as np

_SOURCE=Path(__file__).resolve().parents[1]/'north-star-causal-affine-tracker-dev-v1/tracker.py'
_spec=spec_from_file_location('_frozen_sharpstep_affine',_SOURCE)
_stock=module_from_spec(_spec)
_spec.loader.exec_module(_stock)
CENTER=_stock.CENTER
RADIUS=_stock.RADIUS

class PointTracker(_stock.PointTracker):
    """Image-only, streaming. Set OpenCV to one thread when parallelizing across targets.

    workers=1 uses the batched serial implementation. A single 2-D query always uses the
    original direct implementation. close() or a context manager releases worker threads.
    """
    def __init__(self,image,queries,affine=True,*,workers=1):
        if not isinstance(workers,int) or workers<1:
            raise ValueError('workers must be a positive integer')
        super().__init__(image,queries,affine)
        self._workers=workers
        self._present=np.array([a is not None for a in self.template],dtype=bool)
        self._pool=ThreadPoolExecutor(max_workers=workers) if affine and workers>1 and len(self.xy)>1 else None

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool=None

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()

    def _refine(self,image,labels):
        xy=self.xy
        origin=np.rint(xy).astype(np.int64)
        mask=self.valid & self._present & np.all(origin>=RADIUS,axis=1)
        mask &= (origin[:,0]<image.shape[1]-RADIUS)&(origin[:,1]<image.shape[0]-RADIUS)
        indices=np.flatnonzero(mask)
        if not len(indices):
            return
        linear=self.linear[indices]
        centers=origin[indices]
        seeds=np.empty((len(indices),2,3),dtype='f4')
        seeds[:,:,:2]=linear
        seeds[:,:,2]=CENTER+xy[indices]-centers-linear@CENTER

        def fit_batch(rows):
            passed=[]
            for k in rows:
                i=indices[k]
                x,y=centers[k]
                crop=image[y-RADIUS:y+RADIUS+1,x-RADIUS:x+RADIUS+1]
                try:
                    rho,m=cv2.findTransformECC(self.template[i],crop,seeds[k],cv2.MOTION_AFFINE,_stock.FIT,None,3)
                except cv2.error:
                    continue
                if np.isfinite(rho) and rho>=.85:
                    passed.append((k,m))
            return passed

        if self._pool is None:
            accepted=fit_batch(range(len(indices)))
        else:
            groups=[range(s,len(indices),self._workers) for s in range(min(self._workers,len(indices)))]
            accepted=list(chain.from_iterable(self._pool.map(fit_batch,groups)))
        if not accepted:
            return
        local=np.fromiter((a for a,_ in accepted),dtype=np.intp)
        fits=np.stack([m for _,m in accepted])
        finite=np.isfinite(fits).all(axis=(1,2))
        local=local[finite]
        fits=fits[finite]
        if not len(local):
            return
        matrix=fits[:,:,:2]
        pos=centers[local]+(matrix@CENTER+fits[:,:,2]-CENTER)
        idx=indices[local]
        ok=(pos>=0).all(axis=1)&(pos[:,0]<image.shape[1])&(pos[:,1]<image.shape[0])
        ok &= (np.linalg.norm(pos-xy[idx],axis=1)<=3.)&(np.linalg.det(matrix)>0.)
        j=np.flatnonzero(ok)
        if not len(j):
            return
        singular=np.linalg.svd(matrix[j],compute_uv=False)
        j=j[(singular[:,0]<=1.55)&(singular[:,-1]>=.65)]
        ids=idx[j]
        self.linear[ids]=matrix[j]
        self.xy[ids]=pos[j]
        labels[ids]='affine'

    def advance(self,image):
        if not self.affine or len(self.xy)<=1:
            return super().advance(image)
        assert image.dtype==np.uint8 and image.shape==self.image.shape
        labels=np.full(len(self.xy),'lost',dtype='U8')
        if self.valid.any():
            last=self.xy[:,None].copy()
            tracked,forward,_=cv2.calcOpticalFlowPyrLK(self.image,image,last,None,**_stock.LK)
            back,backward,_=cv2.calcOpticalFlowPyrLK(image,self.image,tracked,None,**_stock.LK)
            self.valid &= forward[:,0].astype(bool)&backward[:,0].astype(bool)&(np.linalg.norm(back[:,0]-last[:,0],axis=1)<=2.)
            self.xy=tracked[:,0].copy()
            labels[self.valid]='lk'
            self._refine(image,labels)
        self.image=image.copy()
        return self.xy.copy(),self.valid.copy(),labels
