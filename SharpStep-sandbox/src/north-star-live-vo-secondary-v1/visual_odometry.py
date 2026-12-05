"""Calibrated monocular relative rotation from six consecutive RGB frames only."""
import cv2
import numpy as np

K=np.array([[276.,0.,191.5],[0.,276.,107.5],[0.,0.,1.]],dtype=np.float64)


def track(gray):
    h,w=gray[0].shape
    mask=np.zeros((h,w),np.uint8);mask[8:-8,8:-8]=255
    corners=cv2.goodFeaturesToTrack(gray[0],350,.01,6.,mask=mask,blockSize=5)
    if corners is None:return np.empty((0,2),np.float32),np.empty((0,2),np.float32),0
    first=corners[:,0].copy()
    current=first.copy()
    n=len(first)
    lk=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
    for previous,image in zip(gray,gray[1:]):
        if not len(current):break
        nxt,valid_forward,_=cv2.calcOpticalFlowPyrLK(previous,image,current[:,None],None,**lk)
        if nxt is None:return first[:0],current[:0],n
        glob=np.flatnonzero(valid_forward.ravel().astype(bool)&np.isfinite(nxt[:,0]).all(axis=1))
        if not len(glob):return first[:0],current[:0],n
        q=nxt[glob,0]
        rev,valid_reverse,_=cv2.calcOpticalFlowPyrLK(image,previous,q[:,None],None,**lk)
        if rev is None:return first[:0],current[:0],n
        ok=valid_reverse.ravel().astype(bool)&(np.linalg.norm(rev[:,0]-current[glob],axis=1)<=1.)
        x,y=q.T;ok&=(x>=8)&(x<w-8)&(y>=8)&(y<h-8)
        first,current=first[glob[ok]],q[ok]
    return first,current,n


def interval(gray,ordinal):
    record={'initial':0,'tracked':0,'epipolar':0,'cheirality':0}
    def lost(reason):return record|{'status':reason,'rotation':np.eye(3).tolist()}
    try:
        first,last,n=track(gray);record.update(initial=n,tracked=len(first))
        if len(first)<20:return lost('too_few_tracks')
        cv2.setRNGSeed(266779+ordinal)
        E,mask=cv2.findEssentialMat(first,last,K,method=cv2.RANSAC,prob=.999,threshold=1.,maxIters=1000)
        if E is None or mask is None or not np.isfinite(E).all() or E.shape[1]!=3 or E.shape[0]%3:return lost('invalid_essential')
        mask=mask.astype(np.uint8).reshape(-1,1);inside=int(np.count_nonzero(mask));record['epipolar']=inside
        if inside<16 or inside<.40*len(first):return lost('weak_epipolar')
        best=-1;rotation=None
        for candidate in E.reshape(-1,3,3):
            nvalid,r,_,_=cv2.recoverPose(candidate,first,last,K,mask=mask.copy())
            if np.isfinite(r).all() and abs(np.linalg.det(r)-1.)<1e-5 and np.linalg.norm(r.T@r-np.eye(3))<1e-5 and nvalid>best:
                best=int(nvalid);rotation=r
        record['cheirality']=max(best,0)
        if rotation is None:return lost('invalid_recovered_rotation')
        if best<12 or best<.40*inside:return lost('weak_cheirality')
        return record|{'status':'ok','rotation':rotation.tolist()}
    except cv2.error:
        return lost('opencv_numerical_failure')


def estimate(rgb):
    if rgb.dtype!=np.uint8 or rgb.shape!=(36,216,384,3):
        raise ValueError(f'Unexpected camera frames {rgb.shape} {rgb.dtype}')
    gray=[cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY) for frame in rgb]
    return [interval(gray[start:start+6],i) for i,start in enumerate(range(0,35,5))]
