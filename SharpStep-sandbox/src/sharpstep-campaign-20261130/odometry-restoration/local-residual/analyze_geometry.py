"""One fixed receiver and identical previous frames for the pose/depth/visibility factorial experiment."""
from pathlib import Path
import sys,time,itertools
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from clock_network import *
from scipy.ndimage import maximum_filter,minimum_filter
H=P.parent
PHASE_DIR={'dev':SRC}
MODES=['g','s']+[''.join(map(str,k)) for k in itertools.product(range(2),repeat=3)]+['r11','t11']
def map_metric(rot,t,d):
    q=cv2.transform(RAY,rot.astype('f4'))+np.asarray(t,dtype='f4')/np.asarray(d,dtype='f4')[...,None]
    x=q[...,0];valid=x>0
    xx=np.maximum(x,1e-4)
    m=np.stack((191.5-276.*q[...,1]/xx,107.5-276.*q[...,2]/xx),axis=-1).astype('f4')
    m[~valid]=-1.e4
    return m,x*d
def get_window(spec,start,root=SRC,right_dir=H/'data'):
    key=spec['clip_id'];l=200;ms=8;field='raw_200_8'
    with np.load(root/'images'/key/f'{start}.npz') as left,np.load(right_dir/key/f'{start}.npz') as right:
        raw=left[field][-12:];ts=left['centers'][1:];sharp=left['sharp'][1:];truth=left['truth'];n=int(left['n_all'])
        right_photo=photo(right[field],l,ms);depth=right['depth'];ref=(right['reference_camera_xyz'],right['reference_camera_rot'])
    cfg=read(H/'fk.json');sel=read(H/'clock-selection.json')
    with np.load(root/'motion'/(key+'.npz')) as z:
        od,lstate=shifts(z,np.array(cfg['params']),cfg['threshold_n'],sel['alpha'],sel['beta']);sensors=reference.sensors(z)
    close=ts+ms/2000;est=causal_pose(od,lstate,ts,close)
    x=nn.sequence(raw,*sensors,ts,l,ms);_,ra=causal_pose(od,lstate,ts-ms/2000,close);_,rb=causal_pose(od,lstate,close,close)
    for j,m in enumerate(ra.swapaxes(1,2)@rb):x[j,:,:,9:11]=np.rint(np.clip(128.+12.*(rotation_map(m)-GRID),0.,255.)).astype('u1')
    ph=list(x[...,3:6].copy());g=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in ph]
    sd,valid=map(np.stack,zip(*(stereo(a,b,4.) for a,b in zip(ph,right_photo))))
    return dict(raw=raw,ts=ts,sharp=sharp,truth=truth,n=n,right=right_photo,depth=depth,ref=ref,est=est,x=x,ph=ph,g=g,sd=sd,valid=valid)
def exact_visible(w,j,k):
    r,t=relative(w['ref'],j,k);m,z=map_metric(r,t,w['depth'][j])
    return visible(m,z,w['depth'][k]).astype('f4')
def geomap(w,j,k,kind,exact_depth):
    rr,rt=relative(w['ref'],j,k);r,t=relative(w['est'],j,k)
    r=rr if kind in ('1','r') else r
    t=rt if kind in ('1','t') else t
    d=w['depth'][j] if exact_depth else w['sd'][j]
    return map_metric(r,t,d)[0]
def warp_many(w,arm):
    images=w['ph'];out=[images[0]]
    for j in range(1,len(images)):
        total=images[j].astype('f4');weight=np.ones(total.shape[:2],'f4')
        for k in range(j-1,max(-1,j-4),-1):
            m=geomap(w,j,k,arm[0],arm[1]=='1')
            if arm[2]=='1':conf=exact_visible(w,j,k)
            else:
                f=geomap(w,k,j,arm[0],arm[1]=='1')
                e=np.linalg.norm(m+warp(f-GRID,m)-GRID,axis=2)
                conf=np.exp(-.5*(e/1.25)**2)*inside(m)
            aligned,wgt=normalized(images[j],images[k],m,conf,200.)
            total+=wgt[...,None]*aligned;weight+=wgt
        out.append(byte(total/weight[...,None]))
    return out
def observed_history(w,arm):
    if arm not in ('g','s'):return warp_many(w,arm)
    def mapping(j,k):return dis(w['g'][j],w['g'][k],project(w['est'],j,k,w['sd'][j] if arm=='s' else 4.,rotate_only=arm=='g'))
    return produce(w['ph'],200,mapping)[0]
def local_masks(d):
    inv=1/np.maximum(d,.1)
    jump=(maximum_filter(inv,(1,3,3))-minimum_filter(inv,(1,3,3)))>.12
    edge=maximum_filter(jump,(1,5,5))
    return dict(all=np.ones(d.shape,bool),near1=d<1,one_two=(d>=1)&(d<2),far=d>=2,boundary=edge,near_boundary=(d<1)&edge,near_interior=(d<1)&~edge)
def track_points(pred,w):
    import tracking
    gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in pred];t=w['truth']
    if not t.shape[1]:return np.zeros(0),np.zeros(0)
    xy,*_=tracking.track('stock',gray,np.arange(12)/30,t[0],None)
    e=np.linalg.norm(xy-t,axis=-1)/2.
    return np.clip(np.nan_to_num(e[-1],nan=2),0,2),np.logical_and.accumulate(np.isfinite(e)&(e<=.75),axis=0)[-1]
def measure(w,pred,masks):
    loss=(pred.astype('f4')-w['sharp'])**2
    data={}
    for name,mask in masks.items():
        mse=[float(a[m].mean()) for a,m in zip(loss,mask) if m.any()]
        data[name]=dict(db=np.mean(10*np.log10(255**2/np.array(mse))) if mse else None,
                        sq=float(loss[mask].sum(dtype='f8')) if mse else 0.,pixels=int(mask.sum()))
    e,ret=track_points(pred,w)
    return dict(local=data,e=e.tolist(),ret=ret.tolist(),n=w['n'])
def lane(i):
    bind(i);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    bank=nn.weights(841135,['motion'])
    for spec in specs()[30:45][i::4]:
        key=spec['clip_id']
        for start in (38,98):
            target=P/'factor'/key/f'{start}.json'
            if target.exists():continue
            w=get_window(spec,start);masks=local_masks(w['depth']);rows={}
            mask_change=[(~exact_visible(w,j,j-1).astype(bool))[w['depth'][j]<1].mean() for j in range(1,12) if (w['depth'][j]<1).any()]
            for arm in MODES:
                hist=observed_history(w,arm);x=w['x'];x[...,6:9]=hist
                pred=nn.output(bank,x,200,8)['motion'];rows[arm]=measure(w,pred,masks)
            write(target,dict(rows=rows,geom=dict(near1=np.mean(w['depth']<1),edge=masks['boundary'].mean(),near1_sgbm=w['valid'][w['depth']<1].mean() if (w['depth']<1).any() else None,
                near1_occlusion=float(np.mean(mask_change)) if mask_change else None)))
        print(key,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
