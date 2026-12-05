"""One causal proposal stream and matched decoders on classic or learned RGB."""
import hashlib
import cv2
import numpy as np
from reader import DICT, MEM, polygon, flow, unwrap, decode, output
from raw_camera.runtime import RawCamera
from raw_camera.history import History
from raw_camera.mosaic import mhc, filter_planes, to8


def detector():
    param=cv2.aruco.DetectorParameters()
    param.adaptiveThreshWinSizeMin=9
    param.adaptiveThreshWinSizeMax=41
    param.adaptiveThreshWinSizeStep=16
    param.adaptiveThreshConstant=4
    param.minMarkerPerimeterRate=.025
    param.maxMarkerPerimeterRate=2.
    param.minDistanceToBorder=2
    param.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_NONE
    return cv2.aruco.ArucoDetector(DICT,param)


def perimeter_samples(inner):
    # Cell centres of the black ring and a strip of quiet zone on all four sides.
    radius=.4375 if inner else .5625
    space=np.linspace(-.375,.375,7)
    a=np.full_like(space,radius)
    xy=np.concatenate([np.stack((space,a),1),np.stack((space,-a),1),
                       np.stack((a,space),1),np.stack((-a,space),1)])+.5
    u,v=xy.T
    return np.stack(((1-u)*(1-v),u*(1-v),u*v,(1-u)*v),axis=1).astype('f4')

INNER=perimeter_samples(True)
OUTER=perimeter_samples(False)


class Proposals:
    def __init__(self):
        self.det=detector()
        self.gray=None
        self.last=[]

    def step(self,gray):
        big=cv2.resize(gray,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC)
        accepted,_,rejected=self.det.detectMarkers(big)
        quads=[((polygon(q)+.5)/1.5-.5,0) for q in list(accepted)+list(rejected)]
        if self.gray is not None:
            for q,age in self.last:
                if age<2:
                    new=flow(self.gray,gray,q)
                    if new is not None:quads.append((new,age+1))
        self.gray=gray
        if not quads:
            self.last=[]
            return []
        arr=np.stack([q for q,_ in quads]);ages=np.array([i for _,i in quads])
        edges=np.linalg.norm(arr-np.roll(arr,1,axis=1),axis=2)
        length=edges.mean(axis=1)
        valid=(length>=10)&(length<=75)&(edges.max(axis=1)<1.9*length)&(edges.min(axis=1)>.45*length)
        arr,ages,length=arr[valid],ages[valid],length[valid]
        if len(arr)==0:
            self.last=[]
            return []
        def values(matrix):
            xy=np.einsum('nk,bkc->bnc',matrix,arr)
            return cv2.remap(gray,xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        score=np.median(values(OUTER),1)-np.median(values(INNER),1)
        selected=[]
        centers=arr.mean(axis=1)
        for k in np.argsort(-score,kind='stable'):
            if score[k]<3:break
            if any(np.linalg.norm(centers[k]-centers[j])<.17*min(length[k],length[j])
                   and abs(length[k]-length[j])<.25*length[k] for j in selected):continue
            selected.append(k)
            if len(selected)==24:break
        picks=[(arr[k],int(ages[k])) for k in selected]
        self.last=picks[:6]
        return picks


def refine(gray,q):
    if np.any(q<1) or np.any(q[:,0]>gray.shape[1]-2) or np.any(q[:,1]>gray.shape[0]-2):return q
    refined=cv2.cornerSubPix(gray,q.copy(),(2,2),(-1,-1),(3,12,.025))
    if not cv2.isContourConvex(refined) or np.linalg.norm(q-refined,axis=1).max()>2.5:return q
    return refined


class Split:
    def __init__(self,mode,net):
        self.cfa=mode=='split_cfa'
        self.geometry=Proposals()
        self.net=net if self.cfa else None
        if self.cfa:
            self.net.reset()
        else:self.hist=History()
        self.proposal_log={}

    def process(self,raw,center,l,ms):
        if self.cfa:
            image=self.net.process(raw,center,l,ms)
            classic=self.net.history.average
        else:
            linear=to8((raw.astype('f4')-128)*(255./3840))
            image=self.hist.update(to8(mhc(filter_planes(linear,l,ms))),l*ms/8)
            classic=image
        return cv2.cvtColor(classic,cv2.COLOR_RGB2GRAY),cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)

    def step(self,images):
        base,signal=images
        quads=self.geometry.step(base)
        digest=hashlib.sha256()
        for q,age in quads:
            digest.update(q.tobytes());digest.update(bytes([age]))
        self.proposal_log=dict(count=len(quads),sha256=digest.hexdigest())
        reads={}
        for q,age in quads:
            refined=refine(signal,q)
            for candidate,priority in ((refined,0),(q,1)):
                cells=unwrap(signal,candidate)
                if cells is None:continue
                match=decode(cells,2)
                if match is None:continue
                ident,rotation,distance=match
                margin=np.mean((2*np.rot90(MEM[ident],rotation).astype('f4')-1)*(cells-.5))
                rank=(distance,-margin,priority)
                if ident not in reads or rank<reads[ident][0]:
                    reads[ident]=(rank,output(ident,np.roll(candidate,rotation,axis=0),'split_refined' if not priority else 'split_seed'))
        return [v for _,v in reads.values()]
