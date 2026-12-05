from data import *
N=192;H=320;W=480
cfg=dict(winSize=(31,31),maxLevel=3,criteria=(3,36,.005),minEigThreshold=1e-4)
def corners(im):
    pts=[];h,w=im.shape
    for iy in range(4):
        for ix in range(6):
            y1=max(10,iy*h//4);y2=min(h-10,(iy+1)*h//4);x1=max(10,ix*w//6);x2=min(w-10,(ix+1)*w//6)
            a=cv2.goodFeaturesToTrack(im[y1:y2,x1:x2],8,.015,8,blockSize=5)
            if a is not None:pts.extend(a[:,0]+[x1,y1])
    return np.array(pts,'f4').reshape(-1,2)
def rect(im,p):
    x,y=np.meshgrid(np.arange(-4,5,dtype='f4'),np.arange(-4,5,dtype='f4'))
    u=p[:,0,None]+x.reshape(1,-1);v=p[:,1,None]+y.reshape(1,-1)
    z=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f4');z-=z.mean(1,keepdims=True)
    return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-5)
def track(a,b,p,k,d,geometric):
    if not len(p):return p.copy(),np.zeros((4,0),bool)
    q,st,_=cv2.calcOpticalFlowPyrLK(a,b,p[:,None],None,**cfg);back,bs,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**cfg)
    q=q[:,0];bo=(q[:,0]>=6)&(q[:,0]<W-6)&(q[:,1]>=6)&(q[:,1]<H-6)
    fb=bo&st[:,0].astype(bool)&bs[:,0].astype(bool)&(np.linalg.norm(back[:,0]-p,axis=1)<=.55)
    corr=np.einsum('ij,ij->i',rect(a,p),rect(b,q));good=fb&(corr>=.80);geom=good.copy()
    if geometric:
        geom[:]=False
        if good.sum()>=8:
            ua,ub=[cv2.fisheye.undistortPoints(v[good,None].astype('f8'),k,d).reshape(-1,2)*k[0,0] for v in (p,q)]
            cv2.setRNGSeed(1751);hm,hmok=cv2.findHomography(ua,ub,cv2.RANSAC,1.4,maxIters=600,confidence=.995)
            cv2.setRNGSeed(1751);fm,fmok=cv2.findFundamentalMat(ua,ub,cv2.FM_RANSAC,1.0,.995,500)
            ids=np.flatnonzero(good)
            for mat,flag in ((hm,hmok),(fm,fmok)):
                if mat is not None and mat.shape==(3,3) and np.isfinite(mat).all() and flag is not None and flag.sum()>=8:
                    geom[ids[flag.ravel().astype(bool)]]=True
    return q,np.stack((bo,fb,good,geom))
def lane(tag):
    bind(ordered.index(tag));path=P/'labels'/(tag+'.npz');src=CACHE/tag/'hdr_frames.tar'
    if path.exists():return
    with np.load(P/'sensors'/(tag+'.npz')) as z:k=z['k'];d=z['d']
    imgs=[];result={}
    with tarfile.open(src) as aa:
        for i in range(100,701):
            z=np.frombuffer(aa.extractfile(f'hdr_front/{i:06d}.jpeg').read(),'u1');a=cv2.imdecode(z,cv2.IMREAD_GRAYSCALE)
            assert a.shape==(1280,1920);imgs.append(cv2.resize(a,(480,320),interpolation=cv2.INTER_AREA))
    for j in range(1,600):
        p=corners(imgs[j]);q,h=track(imgs[j],imgs[j-1],p,k,d,False);r,g=track(imgs[j],imgs[j+1],p,k,d,True)
        values=dict(xy=p,prev=q,target=r,has=np.ones(len(p),bool),past=h[-1],next_fb=g[1],next_ncc=g[2],valid=g[-1])
        for name,val in values.items():
            if name not in result:result[name]=np.zeros((599,N)+val.shape[1:],dtype=val.dtype)
            result[name][j-1,:len(p)]=val
    path.parent.mkdir(exist_ok=True);np.savez_compressed(path,**result)
    dest=P/'working-rgb';dest.mkdir(exist_ok=True);np.save(dest/(tag+'.npy'),np.stack(imgs))
if __name__=='__main__':
    split=sys.argv[1];tags=list(SPEC['train' if split=='train' else 'holdout'])
    with ProcessPoolExecutor(4) as q:list(q.map(lane,tags))
