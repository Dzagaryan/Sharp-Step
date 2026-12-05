"""CPU-bounded monocular frontend. All coordinates for geometry refer to 480-by-320 pixels."""
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from visual import enough, normalized, rotation_fit, unit


def geometry(start, end, k, d):
    n = len(start)
    if n < 12:
        return None
    a, b = normalized(start,k,d), normalized(end,k,d)
    ra, rb = unit(a), unit(b)
    f = (k[0,0]+k[1,1])/2
    # Small fixed set of hypotheses plus a fit on all available rays.
    rng = np.random.default_rng(26901)
    ix = np.array([rng.choice(n,3,replace=False) for _ in range(12)])
    candidates = np.concatenate([rotation_fit(ra,rb)[None],rotation_fit(ra[ix],rb[ix])])
    cosines = np.einsum("mij,nj,ni->mn",candidates,ra,rb,optimize=True)
    threshold = np.cos(1.5/f)
    masks = cosines>=threshold
    chosen = masks[masks.sum(1).argmax()]
    if enough(chosen,start,.65):
        rot=rotation_fit(ra[chosen],rb[chosen])
        valid=np.einsum("ij,nj,ni->n",rot,ra,rb)>=threshold
        if enough(valid,start,.65):
            return Rotation.from_matrix(rot).inv().as_rotvec().tolist()
    cv2.setRNGSeed(2902)
    ess, mask = cv2.findEssentialMat(a,b,np.eye(3),method=cv2.RANSAC,prob=.99,threshold=1.5/f,maxIters=96)
    if ess is None or ess.shape!=(3,3) or mask is None:
        return None
    _, rot, _, mask = cv2.recoverPose(ess,a,b,np.eye(3),mask=mask)
    if not enough(mask.ravel().astype(bool),start,.40):
        return None
    return Rotation.from_matrix(rot).inv().as_rotvec().tolist()


def decode(jpeg):
    gray = cv2.imdecode(jpeg,cv2.IMREAD_REDUCED_GRAYSCALE_4)
    assert gray.shape==(320,480)
    return gray


def corners(image, n):
    height,width=image.shape
    roi=np.zeros_like(image)
    roi[height//4:height*3//4] = 255
    p=cv2.goodFeaturesToTrack(image,n,.01,5 if width==480 else 3, mask=roi)
    return np.empty((0,2),"f4") if p is None else p[:,0]


def track(a, b, start, current, half=False):
    if not len(current):
        return start,current
    window=17 if half else 15
    lk=dict(winSize=(window,window),maxLevel=2 if half else 3,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,16,.03))
    source=current[:,None]
    dest,status,_=cv2.calcOpticalFlowPyrLK(a,b,source,None,**lk)
    back,check,_=cv2.calcOpticalFlowPyrLK(b,a,dest,None,**lk)
    q=dest[:,0]
    passed=status[:,0].astype(bool)&check[:,0].astype(bool)&(np.linalg.norm(back[:,0]-current,axis=1)<=(.65 if half else 1))
    passed&=np.all((q>=3)&(q<np.array([b.shape[1],b.shape[0]])-3),axis=1)
    return start[passed],q[passed]


def endpoint(first,last,k,d):
    use=(last[:,1]>=80)&(last[:,1]<240)
    return geometry(first[use],last[use],k,d)


def small(image):
    return cv2.resize(image,(240,160),interpolation=cv2.INTER_AREA)


def direct_prior(first):
    image=small(first)
    return image,corners(image,320)


def direct(prior,last,k,d):
    image,points=prior
    start,end=track(image,small(last),points,points,half=True)
    # Inverse area resize with pixel centers.
    return endpoint(start*2+.5,end*2+.5,k,d)


class Descriptors:
    def __init__(self,count):
        self.orb=cv2.ORB_create(nfeatures=count,nlevels=5,fastThreshold=12)
        self.match=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)
        self.region=np.zeros((320,480),"u1")
        self.region[80:240]=255

    def prepare(self,image):
        key,desc=self.orb.detectAndCompute(image,self.region)
        uv=np.array([p.pt for p in key],"f4").reshape(-1,2)
        return uv,desc

    def solve(self,prior,image,k,d):
        a,da=prior
        b,db=self.prepare(image)
        if da is None or db is None:
            return None
        good=[m for m in self.match.match(da,db) if m.distance<=60]
        if len(good)<12:
            return None
        return geometry(a[[m.queryIdx for m in good]],b[[m.trainIdx for m in good]],k,d)

