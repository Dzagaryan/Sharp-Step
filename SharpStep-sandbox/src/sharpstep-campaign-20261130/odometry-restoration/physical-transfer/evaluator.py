from physical_io import *
from physical_model import Camera,nn,torch,reconstruct
from scipy.ndimage import maximum_filter
REG=('all','near1','one_three','three_eight','far','stereo')
ARMS=('raw','photon','network','g','s','zt_dis','select','select_zero')
def run_track(gray,points,clean):
    pts=points.astype('f4').reshape(-1,1,2);trajectory=[pts[:,0].copy()];active=np.ones(len(pts),bool)
    opts=dict(winSize=(17,17),maxLevel=2,criteria=(3,24,.01)) if clean else dict(winSize=(15,15),maxLevel=2,criteria=(3,25,.01))
    for a,b in zip(gray[:-1],gray[1:]):
        if not active.any():trajectory.append(np.full((len(pts),2),np.nan));continue
        qr=pts[active];new,st,_=cv2.calcOpticalFlowPyrLK(a,b,qr,None,**opts);back,bs,_=cv2.calcOpticalFlowPyrLK(b,a,new,None,**opts)
        j=np.where(active)[0];keep=st[:,0].astype(bool)&bs[:,0].astype(bool)&(np.linalg.norm(back[:,0]-qr[:,0],axis=1)<(.5 if clean else 1.))
        x,y=new[:,0,:].T;keep&=(x>4)&(y>4)&(x<379)&(y<211)
        active[j[~keep]]=False;pts[j[keep]]=new[keep];frame=pts[:,0].copy();frame[~active]=np.nan;trajectory.append(frame)
    return np.array(trajectory)
def gray(fr):return [cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in fr]
def references(L,R,cam,valid):
    data=[cam.stereo(a,b,advanced=True,clean=True) for a,b in zip(L,R)];zs=np.stack([a[0] for a in data]);good=np.isfinite(zs)&valid[None]
    masks=dict(all=np.broadcast_to(valid,zs.shape),near1=good&(zs<1),one_three=good&(zs>=1)&(zs<3),
               three_eight=good&(zs>=3)&(zs<8),far=good&(zs>=8),stereo=good)
    g=gray(L)
    pts=cv2.goodFeaturesToTrack(g[0],400,.008,5,mask=valid.astype('u1')*255,blockSize=5)
    pts=pts[:,0] if pts is not None else np.empty((0,2),'f4')
    if not len(pts):return masks,zs,dict(initial=0,truth=np.empty((12,0,2)),depth=np.empty(0))
    path=run_track(g,pts,True);kept=np.isfinite(path[-1,:,0]);ij=np.rint(pts[kept]).astype(int);z=zs[0,ij[:,1],ij[:,0]]
    return masks,zs,dict(initial=len(pts),truth=path[:,kept],depth=z)
def outcome(img,L,masks,ref):
    loss=(img.astype('f4')-L)**2;rgb={}
    for k,m in masks.items():
        cnt=m.sum((1,2));s=np.sum(np.where(m[...,None],loss,0),axis=(1,2,3),dtype='f8')
        ok=cnt>0;err=s[ok]/(3*cnt[ok]);ps=10*np.log10(255**2/np.maximum(err,1e-14))
        rgb[k]=dict(db=ps.mean() if len(ps) else None,sq=s.sum(),pixels=cnt.sum())
    truth=ref['truth']
    if truth.shape[1]:xy=run_track(gray(img),truth[0],False)
    else:xy=truth.copy()
    e=np.linalg.norm(xy-truth,axis=-1)/2.
    return dict(rgb=rgb,e=np.clip(np.nan_to_num(e[-1],nan=2),0,2).tolist(),ret=np.logical_and.accumulate(np.isfinite(e)&(e<=.75),axis=0)[-1].tolist())
def validity(d,rig,sl):
    src=np.full((rig['shape'][1],rig['shape'][0]),255,'u1')
    return cv2.remap(src,*rig['maps'][0],cv2.INTER_LINEAR)[sl]==255
def process(w,d,rig,prior,bank,ride):
    name=f"{w['block']}-{w['window']}";src=P/'observations'/ride/(name+'.npz')
    while not src.exists():time.sleep(.4)
    with np.load(src) as z:left,right=z['L'],z['R'];lt,rt=z['lt'],z['rt']
    for crop in ('central','lower'):
        k,fb,sl=crop_rig(rig,crop);cam=Camera(k,fb);valid=validity(d,rig,sl)
        L=left[:,sl[0],sl[1]];R=right[:,sl[0],sl[1]]
        mb=None
        for rep in ((0,1) if crop=='central' else (0,)):
            dst=P/'scores'/ride/(name+f'-{crop}-{rep}.json')
            if dst.exists():continue
            if mb is None:mb=references(L,R,cam,valid)
            masks,zs,ref=mb
            sd=414224+int(w['block'])*11939+int(w['window'])*1217+rep*189751+(0 if ride=='short' else 1852346)
            tic=time.perf_counter_ns();imgs,depth,stats=reconstruct(L,R,lt,d,rig,cam,prior,bank,sd);ms=(time.perf_counter_ns()-tic)/1.e6/12
            clean,adv,mask=depth;ok=np.isfinite(zs)&valid
            stats.update(native_min=L.min(),native_max=L.max(),valid=valid.mean(),code_chroma_mean=np.mean(np.ptp(L.astype('f4'),axis=3)),
                         clean_stereo=ok.mean(),new_lr=mask.mean(),stereo_invmae=(abs(1/clean[ok]-1/zs[ok]).mean() if ok.any() else None),
                         improved_invmae=(abs(1/adv[ok]-1/zs[ok]).mean() if ok.any() else None),block_eval_cpu_ms=ms,
                         clock_skew_ms=1000*np.max(abs(lt-rt)),cadence_ms=float(np.mean(np.diff(lt))*1000))
            results={a:outcome(v,L,masks,ref) for a,v in imgs.items()}
            write(dst,dict(methods=results,stats=stats,eligible_depth=[float(x) if np.isfinite(x) else None for x in ref['depth']],initial_anchors=ref['initial']))
            if ride=='short' and rep==0:
                dest=P/'lidar-samples'/crop/(name+'.npz');dest.parent.mkdir(exist_ok=True,parents=True)
                np.savez_compressed(dest,ref=zs[[0,6,11]],base=clean[[0,6,11]],adv=adv[[0,6,11]],stamp=lt[[0,6,11]],K=k)
def lane(args):
    i,ride=args;bind(i);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    bank=nn.weights(841135,['motion']);prior=read(P/'prior.json');d,rig=info(ride)
    for w in read(P/'design.json')[ride][i::4]:
        process(w,d,rig,prior,bank,ride);print(ride,w['block'],w['window'],flush=True)
if __name__=='__main__':
    import time
    ride=sys.argv[1]
    with ProcessPoolExecutor(4) as pool:list(pool.map(lane,[(i,ride) for i in range(4)]))
