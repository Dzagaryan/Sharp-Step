"""Independent camera-coordinate projection and analytical ray/box depth test."""
import cv2
import numpy as np

FLU_TO_CV=np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])
K=np.array([[276.,0.,191.5],[0.,276.,107.5],[0.,0.,1.]])


def check(camera,uv,depth,pos,rot):
    pixels=np.rint(uv).astype(int)
    uf,vf=pixels[0].T
    dp=depth[0,vf,uf].astype('f8')
    p_cv=np.column_stack([(uf-191.5)/276,(vf-107.5)/276,np.ones(len(uf))])*dp[:,None]
    world=pos[0]+p_cv@FLU_TO_CV@rot[0].T
    projection=[]
    stable=np.ones(len(uf),bool)
    id0=None
    errs=[]
    for i,(t,R) in enumerate(zip(pos,rot)):
        world_to_cv=FLU_TO_CV@R.T
        rvec=cv2.Rodrigues(world_to_cv)[0]
        pred=cv2.projectPoints(world,rvec,-world_to_cv@t,K,None)[0].reshape(-1,2)
        projection.append(np.linalg.norm(uv[i]-pred,axis=1))
        # Independently raycast rounded raster locations against the metadata boxes and finite room.
        u,v=pixels[i].T
        local_0=(t-camera.origin)@camera.basis
        ray=(np.column_stack([np.ones(len(u)),(191.5-u)/276,(107.5-v)/276])@R.T)@camera.basis
        inverse=1/np.where(np.abs(ray)<1e-14,np.where(ray<0,-1e-14,1e-14),ray)
        sides=np.where(ray>0,camera.bounds[3:],camera.bounds[:3])
        room=(sides-local_0)*inverse
        face=room.argmin(1)
        best=room.min(1)
        tag=np.where((face==2)&(ray[:,2]<0),1,np.where((face==0)&(ray[:,0]>0),2,6))
        for k,box in enumerate(camera.boxes):
            a,b=(box[:3]-local_0)*inverse,(box[3:]-local_0)*inverse
            lo=np.minimum(a,b).max(1)
            hi=np.maximum(a,b).min(1)
            hit=(lo>0)&(lo<best)&(lo<=hi)
            best[hit]=lo[hit]
            tag[hit]=k+3
        sampled=depth[i,v,u].astype('f8')
        errs.append(np.abs(sampled-best))
        neigh=np.stack([depth[i,v+dj,u+di] for di in (-1,0,1) for dj in (-1,0,1)])
        stable &= neigh.max(0)-neigh.min(0)<.02*sampled
        if id0 is None:
            id0=tag
        stable &= tag==id0
    return dict(projection_px=np.stack(projection),depth_m=np.stack(errs),stable=stable)
