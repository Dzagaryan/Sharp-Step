import os,sys,json,ctypes
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np
from camera import ROOT,W,H,F,CENTRE,pose,times,subset
sys.path.insert(0,str(ROOT.parents[1]/'control_gs'))
from render import texture_atlas,TILE
cv2.setNumThreads(1)
lib=ctypes.CDLL(str(ROOT/'rayrows.so'));call=lib.rayrows
call.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*6+[ctypes.c_int]+[ctypes.c_void_p]*3
call.restype=None
rowt=np.linspace(-10,10,H)
lens=np.r_[F,F,CENTRE]
bounds=np.array([-4.,-4.,-.27,5.,4.,2.2])
def one(r):
    d=ROOT/'routes'/r['key']
    folder=ROOT/'images'/r['key'];folder.mkdir(exist_ok=True,parents=True)
    if (folder/'flow.npz').exists():return
    rng=np.random.default_rng(r['seed'])
    boxes=np.array([[.4,-1.77,-.27,1.3,-1.52,.62],[.45,1.5,-.27,.53,1.57,.82],[2.50,-.45,.05,2.54,.55,.81]])
    boxes[:,[0,3]]+=rng.uniform(-.06,.06,(3,1))
    atlas=texture_atlas(r['seed'])
    data=np.load(d/'obs.npy',mmap_mode='r')
    def image(p,R):
        p,R=np.ascontiguousarray(p,'f8'),np.ascontiguousarray(R,'f8')
        rgb=np.empty((H,W,3),'f4');z=np.empty((H,W),'f4');ids=np.empty((H,W),'u1')
        call(H,W,*[a.ctypes.data for a in (lens,p,R,bounds,boxes,atlas)],TILE,*[a.ctypes.data for a in (rgb,z,ids)])
        assert np.isfinite(z).all() and z.min()>0
        return np.uint8(np.rint(rgb*255)),z,ids
    cs=times(r); feat=[];prev=None
    for c in cs:
        p,R=pose(data,c+rowt);left,z,ids=image(p,R);g=cv2.cvtColor(left,cv2.COLOR_RGB2GRAY)
        v=np.zeros(6,'f4')
        if prev is not None:
            pts=cv2.goodFeaturesToTrack(prev,80,.015,5)
            if pts is not None and len(pts)>4:
                pts2,ok,_=cv2.calcOpticalFlowPyrLK(prev,g,pts,None,winSize=(15,15),maxLevel=2)
                x=pts[ok.ravel()>0].reshape(-1,2);y=pts2[ok.ravel()>0].reshape(-1,2);delta=y-x
                if len(x)>=4:
                    v[:2]=np.median(delta,axis=0);v[2:4]=np.median(abs(delta-v[:2]),axis=0)
                    vec=x-CENTRE;norm=np.sum(vec**2,axis=1)+16
                    v[4]=np.median((vec[:,0]*delta[:,1]-vec[:,1]*delta[:,0])/norm)
                    v[5]=np.median((vec*delta).sum(1)/norm)
        feat.append(v);prev=g
        if r['split']!='train' and c>=1350 and c<=6750 and subset(r,np.array([c]))[0]:
            right,_,_=image(p-.06*R[:,:,1],R)
            pc,Rc=pose(data,np.full(H,c));sharp,zc,idc=image(pc,Rc)
            # Fixed synchronized stereo observer with optical Z=f*b/disparity.
            # Pad the left search boundary by reflection; fill unmatched disparities
            # with nearest valid observation, and with fixed 2m if none is valid.
            l=cv2.copyMakeBorder(g,0,0,32,0,cv2.BORDER_REFLECT_101)
            rr=cv2.copyMakeBorder(cv2.cvtColor(right,cv2.COLOR_RGB2GRAY),0,0,32,0,cv2.BORDER_REFLECT_101)
            sg=cv2.StereoSGBM_create(0,32,5,P1=200,P2=800,disp12MaxDiff=1,uniquenessRatio=8,speckleWindowSize=20,speckleRange=2)
            disparity=sg.compute(l,rr)[:,32:].astype('f4')/16
            valid=disparity>.45
            if valid.any():
                from scipy.ndimage import distance_transform_edt
                idx=distance_transform_edt(~valid,return_distances=False,return_indices=True)
                stereo=(.06*F/disparity[tuple(idx)]).clip(.20,12)
            else:stereo=np.full_like(z,2.)
            np.savez_compressed(folder/f'{c}.npz',left=left,right=right,sharp=sharp,z=z,zc=zc,ids=ids,idc=idc,stereo=stereo,stereo_valid=valid)
    np.savez(folder/'flow.npz',centers=cs,received=cs+12,flow=np.array(feat))
if __name__=='__main__':
    rows=json.loads((ROOT/'routes.json').read_text())
    with ProcessPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(one,rows)):
            if (i+1)%12==0:print('rendered routes',i+1,flush=True)
