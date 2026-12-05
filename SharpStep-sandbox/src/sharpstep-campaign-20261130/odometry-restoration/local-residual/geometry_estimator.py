"""Estimate sample depth and camera translation using only acquired stereo images and joint/IMU dead reckoning."""
import cv2,numpy as np
from scipy.ndimage import distance_transform_edt
YY,XX=np.indices((216,384),dtype='f4')
XY=np.stack(((XX-192)/192.,(YY-108)/108.,np.ones_like(XX)),axis=2)
def sg(a,b):
    # The left buffer of the native matcher is a traversal margin; physical epipolar bounds are enforced below.
    pad=96
    def border(im):return cv2.copyMakeBorder(im,0,0,pad,0,cv2.BORDER_REPLICATE)
    s=cv2.StereoSGBM_create(0,pad,5,200,800,1,31,8,35,2,cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d=s.compute(border(a),border(b))[:,pad:].astype('f4')/16.
    valid=(d>1)&(XX>=d)
    return d,valid
def plane_complete(obs,valid,im):
    rng=np.random.default_rng(41326)
    good=np.flatnonzero(valid.ravel())
    if not len(good):return np.full_like(obs,27.6/4.),np.zeros_like(obs)
    use=rng.choice(good,size=min(2600,len(good)),replace=False)
    A=XY.reshape(-1,3)[use];y=obs.ravel()[use]
    planes=[];remaining=np.ones(len(y),bool)
    for it in range(7):
        a,b=A[remaining],y[remaining]
        if len(a)<32:break
        ix=rng.integers(len(a),size=(64,3))
        mat=a[ix];keep=abs(np.linalg.det(mat))>.012
        if not keep.any():break
        pars=np.linalg.solve(mat[keep],b[ix[keep]][...,None])[:,:,0]
        errors=abs(a@pars.T-b[:,None]);best=np.argmax((errors<1.2).sum(0))
        ok=errors[:,best]<1.2
        if ok.sum()<28:break
        par=np.linalg.lstsq(a[ok],b[ok],rcond=None)[0]
        for scale in (1.0,.8):
            resid=abs(a@par-b)<scale
            if resid.sum()>24:par=np.linalg.lstsq(a[resid],b[resid],rcond=None)[0]
        planes.append(par)
        remaining &=abs(A@par-y)>1.4
    _,ii=distance_transform_edt(~valid,return_indices=True)
    nearest=obs[ii[0],ii[1]]
    best=np.full_like(obs,1.e5);pred=nearest.copy()
    for par in planes:
        fit=XY@par
        inliers=(abs(obs-fit)<1.5)&valid
        if inliers.sum()<35:continue
        far=cv2.distanceTransform((~inliers).astype('u1'),cv2.DIST_L2,3)
        mass=cv2.boxFilter(inliers.astype('f4'),-1,(29,29))
        cost=far+4.*(1.-mass)
        choose=(cost<best)&(fit>1)&(fit<120)
        pred[choose]=fit[choose];best[choose]=cost[choose]
    agree=abs(pred-obs)<1.3
    # Regularize quantized estimates within the measured plane, leave genuine off-plane structure alone.
    result=np.where(valid,np.where(agree,.75*pred+.25*obs,obs),pred)
    reliable=np.where(valid,.95,np.exp(-best/34.)*.78).astype('f4')
    return np.clip(result,1,120),reliable
def depths(left,right):
    a,b=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (left,right)]
    d,ok=sg(a,b)
    rev,valid=sg(cv2.flip(b,1),cv2.flip(a,1));rev=cv2.flip(rev,1);valid=cv2.flip(valid.astype('u1'),1).astype(bool)
    ux=np.rint(XX-d).astype(int).clip(0,383);rows=np.arange(216)[:,None]
    mask=ok&valid[rows,ux]&(abs(rev[rows,ux]-d)<1.3)
    filled,rel=plane_complete(d,mask,a)
    return 27.6/filled,rel,mask
def improve_translation(gray,sd,confidence,est):
    """Update each metric 3-vector in its preceding camera frame with robust stereo-aided optical correspondences."""
    positions,rot=est
    p=np.zeros_like(positions);quality=[];counts=[];old_delta=[];new_delta=[]
    for j in range(1,len(gray)):
        prev=gray[j-1];cur=gray[j];r=rot[j-1].T@rot[j]
        prior=rot[j-1].T@(positions[j]-positions[j-1]);t=prior.copy()
        q=cv2.goodFeaturesToTrack(cur,650,.007,4,mask=(confidence[j]>.4).astype('u1')*255,blockSize=5)
        if q is None:q=np.empty((0,1,2),dtype='f4')
        initial=len(q)
        if initial>=12:
            lk=dict(winSize=(17,17),maxLevel=2,criteria=(3,24,.01))
            xy,st,_=cv2.calcOpticalFlowPyrLK(cur,prev,q,None,**lk)
            back,bs,_=cv2.calcOpticalFlowPyrLK(prev,cur,xy,None,**lk)
            match=st[:,0].astype(bool)&bs[:,0].astype(bool)&(np.linalg.norm(back[:,0]-q[:,0],axis=1)<.45)
            q=q[:,0][match];xy=xy[:,0][match]
            ix=np.rint(q).astype(int);z=sd[j][ix[:,1],ix[:,0]]
            rays=np.stack((np.ones(len(q)),(191.5-q[:,0])/276,(107.5-q[:,1])/276),axis=1)
            X=(rays*z[:,None])@r.T
            a=(191.5-xy[:,0])/276;b=(107.5-xy[:,1])/276
            A=np.zeros((len(a),2,3));A[:,0,0]=-a;A[:,1,0]=-b;A[:,0,1]=1;A[:,1,2]=1
            B=np.stack((a*X[:,0]-X[:,1],b*X[:,0]-X[:,2]),axis=1)
            gain=(276/np.maximum(X[:,0],.25))[:,None,None];A*=gain;B*=gain[...,0]
            for _ in range(4):
                residual=np.linalg.norm(np.einsum('nij,j->ni',A,t)-B,axis=1)
                weights=np.minimum(1,.50/np.maximum(residual,.0001))**2
                if (weights>.3).sum()<12:break
                av=(A*np.sqrt(weights)[:,None,None]).reshape(-1,3);bv=(B*np.sqrt(weights)[:,None]).ravel()
                # 3 mm prior at a 0.5-pixel observation scale.
                reg=(.5/.003)**2
                t=np.linalg.solve(av.T@av+reg*np.eye(3),av.T@bv+reg*prior)
            delta=t-prior;length=np.linalg.norm(delta)
            if length>.008:t=prior+delta*(.008/length)
            counts.append(len(q))
        else:counts.append(0)
        old_delta.append(prior);new_delta.append(t)
        p[j]=p[j-1]+rot[j-1]@t
    return (p,rot),np.array(counts),np.array(old_delta),np.array(new_delta)
