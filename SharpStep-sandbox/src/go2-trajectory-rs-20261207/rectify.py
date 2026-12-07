"""Reproject actual source pixels into midpoint. No photometric deconvolution."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import ctypes,csv,hashlib,json,sys
import cv2,numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.interpolate import CubicSpline
from camera import ROOT,W,H,F,CENTRE,TAU,relpose

RS=('aibo-yaw','gyro-row','slerp-plane','differential','se3-bspline','two-axis-bands','gyro-parallax','tile-planes','local-accel','row-confidence')
X,Y=np.meshgrid(np.arange(W),np.arange(H))
UV=np.stack((X,Y),-1)
RAY=np.concatenate((np.ones((H,W,1)),(CENTRE-UV)/F),-1).astype('f4')
TIM=np.linspace(-.5,.5,H)
LIB=ctypes.CDLL(str(ROOT/'splat.so'));DRAW=LIB.paint_forward
DRAW.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*5;DRAW.restype=None
cv2.setNumThreads(1)
def dense_path(knots,q):
    p=np.stack([np.interp(q,TAU,col) for col in knots[:,:3].T],1)
    rot=Slerp(TAU,Rotation.from_rotvec(knots[:,3:]))(q).as_rotvec()
    return np.column_stack((p,rot))
def exponential(v):
    a=v[:,3:];theta=np.linalg.norm(a,axis=1)[:,None]
    b=np.cross(a,v[:,:3]);d=np.cross(a,b)
    # Stable Taylor terms near the origin.
    th=np.maximum(theta,1e-8)
    A=.5*np.sinc(th/(2*np.pi))**2
    B=np.where(th<.001,1/6-th**2/120,(1-np.sinc(th/np.pi))/th**2)
    return v[:,:3]+A*b+B*d,Rotation.from_rotvec(a)
def relative_log(p,q,p1,q1):
    dp=q.inv().apply(p1-p);w=(q.inv()*q1).as_rotvec()
    th=np.linalg.norm(w,axis=1)[:,None];t=np.maximum(th,1e-8)
    coef=np.where(t<.001,1/12+t*t/720,(1-t/(2*np.tan(t/2)))/t**2)
    return np.column_stack((dp-.5*np.cross(w,dp)+coef*np.cross(w,np.cross(w,dp)),w))
def spline(knots,times):
    # Cumulative cubic SE(3) B-spline using observed knot poses as controls.
    # Extrapolate endpoint virtual knots with constant body twist.
    pos=knots[:,:3].astype(float);rot=Rotation.from_rotvec(knots[:,3:])
    steps=relative_log(pos[:-1],rot[:-1],pos[1:],rot[1:])
    pp,rr=exponential(-steps[:1]);first=pos[0]+rot[0].apply(pp)
    pe,re=exponential(steps[-1:]);last=pos[-1]+rot[-1].apply(pe)
    p=np.vstack((first,pos,last));q=Rotation.concatenate([rot[0]*rr,rot,rot[-1]*re])
    changes=relative_log(p[:-1],q[:-1],p[1:],q[1:])
    def at(t):
        k=np.minimum(np.floor((t+.5)*8+1e-9).astype('i4'),7);u=(t+.5)*8-k
        weights=[(5+3*u-3*u*u+u**3)/6,(1+3*u+3*u*u-2*u**3)/6,u**3/6]
        xyz=p[k].copy(); orient=q[k]
        for j,w in enumerate(weights):
            d,s=exponential(changes[k+j]*w[:,None]);xyz+=orient.apply(d);orient=orient*s
        return xyz,orient
    xyz,orient=at(times);p0,q0=at(np.array([0.]))
    return np.column_stack((q0.inv().apply(xyz-p0),(q0.inv()*orient).as_rotvec()))
def curves(line,knots):
    # End/center pose interpolation for the sparse first/last-row motion model.
    sparse=knots[[0,4,8]];u=np.array([-.5,0,.5])
    half=np.column_stack([np.interp(TIM,u,v) for v in sparse[:,:3].T]+[v for v in Slerp(u,Rotation.from_rotvec(sparse[:,3:]))(TIM).as_rotvec().T])
    yaw=np.zeros_like(line);yaw[:,5]=TIM*(knots[-1,5]-knots[0,5])
    orient=line.copy();orient[:,:3]=0
    two=line.copy();two[:,3]=0
    basis=np.stack((TAU,TAU**2),1)
    quad=np.stack((TIM,TIM**2),1)@np.linalg.lstsq(basis,knots,rcond=None)[0]
    # Local quadratic estimates for three overlapping controls per row.
    idx=np.clip(np.rint((TIM+.5)*8).astype(int),1,7)
    a=8*(TIM-TAU[idx])
    local=(knots[idx]+.5*a[:,None]*(knots[idx+1]-knots[idx-1])+.5*a[:,None]**2*(knots[idx+1]+knots[idx-1]-2*knots[idx]))
    return [yaw,orient,half,quad,spline(knots,TIM),two,line,half,local,line]
def tile_depth(z):
    inv=1/z;out=np.empty_like(z)
    for i in range(0,H,12):
        for j in range(0,W,16):
            tile=inv[i:i+12,j:j+16]
            # Three-point robust tangent plane in inverse depth over an image tile.
            yy,xx=np.indices(tile.shape);lx=xx-xx.mean();ly=yy-yy.mean()
            dx=np.median(np.diff(tile,axis=1));dy=np.median(np.diff(tile,axis=0))
            out[i:i+12,j:j+16]=np.maximum(.08,np.median(tile-dx*lx-dy*ly)+dx*lx+dy*ly)
    return 1/out
def depth_inputs(z,valid):
    med=cv2.medianBlur(z,5)
    inv=1/z
    local=(.7*inv+.3/cv2.medianBlur(z,3))
    guided=np.where(valid,z,1/np.maximum(local,.08))
    # Smooth uncertainty across invalid stereo matches only; provided perfect-depth observations are valid.
    confidence=np.where(valid,z,med)
    strips=np.repeat(np.median(z.reshape(H,W//16,16),axis=2),16,axis=1)
    return [z,z,np.full_like(z,np.median(z)),z,z,strips,guided,tile_depth(z),z,confidence]
def project(curve,z,linear=False):
    p=curve[:,:3].astype('f4');w=curve[:,3:].astype('f4')
    if linear:
        dq=np.cross(w[:,None],RAY)+p[:,None]/z[:,:,None]
        uv=UV-F*(dq[:,:,1:]-RAY[:,:,1:]*dq[:,:,:1])
        return np.ascontiguousarray(uv,'f4'),np.ascontiguousarray(z*(1+dq[:,:,0]),'f4')
    rot=Rotation.from_rotvec(w).as_matrix().astype('f4')
    ray=(RAY@rot.transpose(0,2,1))*z[:,:,None]+p[:,None,:]
    return np.ascontiguousarray(CENTRE-F*ray[:,:,1:]/ray[:,:,:1],'f4'),np.ascontiguousarray(ray[:,:,0])
def visibility(uv,z,a):
    ix=np.rint(uv[:,:,0]).astype(int).clip(0,W-1);iy=np.rint(uv[:,:,1]).astype(int).clip(0,H-1)
    return ((uv[:,:,0]>=3)&(uv[:,:,0]<=W-4)&(uv[:,:,1]>=3)&(uv[:,:,1]<=H-4)&(a['ids']==a['idc'][iy,ix])&(np.abs(a['zc'][iy,ix]-z)<.03+.03*z))
def paint(uv,z,rgb):
    o=np.empty_like(rgb);v=np.empty(rgb.shape[:2],'u1')
    DRAW(H,W,*[x.ctypes.data for x in (uv,z,rgb,o,v)])
    return o,v
def one(params):
    r,paths,split=params;key=r['key'];obs=np.load(ROOT/'routes'/key/'obs.npy',mmap_mode='r')
    out=ROOT/'rectification'/split;dest=out/f'{key}.csv'
    if dest.exists():return
    rows=[];hist=np.zeros((3,2,10,502),'i8')
    cuts=np.r_[np.arange(501)*.02,np.inf]
    folder=ROOT/'images'/key
    for f in sorted(folder.glob('[0-9]*.npz')):
        c=int(f.stem)
        with np.load(f) as a: inp={k:a[k] for k in a.files}
        z=inp['z'];dz=[depth_inputs(z,np.ones_like(z,bool)),depth_inputs(inp['stereo'],inp['stereo_valid'])]
        gold=relpose(obs,np.array([c]),20*TIM)[0];gk=relpose(obs,np.array([c]),20*TAU)[0]
        ref,refz=project(gold,z)
        keep=visibility(ref,refz,inp)
        # Shared regular sample for spatial p95, full visible grid for per-frame mean.
        sparse=keep & (X%4==0)&(Y%4==0)
        raw=np.linalg.norm(ref-UV,axis=-1);meanraw=raw[keep].mean()
        assert keep.sum()>W*H*.5
        for pi,ptype in enumerate(('best','true','worst')):
            knots=gk if ptype=='true' else paths[ptype][c]
            line=gold if ptype=='true' else dense_path(knots,TIM)
            cs=curves(line,knots)
            for di,dep in enumerate(('truth','stereo')):
                for mi,(name,motion,depth) in enumerate(zip(RS,cs,dz[di])):
                    uv,depthmid=project(motion,depth,mi==3)
                    im,cov=paint(uv,depthmid,inp['left'])
                    err=np.linalg.norm(uv-ref,axis=2)
                    visible=err[keep]
                    counts,_=np.histogram(err[sparse],bins=cuts)
                    hist[pi,di,mi,:len(counts)]+=counts
                    close=keep&(z<1);far=keep&(z>=2)
                    mse=np.square(im.astype('f4')-inp['sharp']).mean(2)
                    rows.append((key,c,ptype,dep,name,float(meanraw),float(visible.mean()),float(np.quantile(visible,.95)),int(keep.sum()),int(close.sum()),int(far.sum()),float(err[close].sum()),float(err[far].sum()),float(cov.mean()),float(mse[cov.astype(bool)].mean()),hashlib.blake2b(im,digest_size=12).hexdigest()))
                    if c==min(paths['best']) and key in ('00-stop','01-reverse') and mi in (0,9):
                        ex=out/'examples';ex.mkdir(exist_ok=True)
                        cv2.imwrite(str(ex/f'{key}_{c}_{ptype}_{dep}_{name}.png'),cv2.cvtColor(np.concatenate((inp['left'],im,inp['sharp']),axis=1),cv2.COLOR_RGB2BGR))
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.writer(f);writer.writerow(('route','center','path','depth','method','raw','error','p95_frame','visible','near_n','far_n','near_sum','far_sum','coverage','rgb_mse','rgb_hash'));writer.writerows(rows)
    np.save(out/f'{key}-hist.npy',hist);tmp.replace(dest)
def run(split):
    if split=='test':assert (ROOT/'rectification'/'selection.json').exists()
    rows=[r for r in json.loads((ROOT/'routes.json').read_text()) if r['split']==split]
    folder=ROOT/'rectification'/split;folder.mkdir(parents=True,exist_ok=True)
    s=json.loads((ROOT/'selection.json').read_text());poses={}
    meta=np.genfromtxt(ROOT/'arrays_causal'/split/'ids.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
    for typ in ('best','worst'):
        with np.load(ROOT/'scores'/split/(s[typ]+'.npz')) as z:poses[typ]=z['pose'][1]
    args=[]
    for r in rows:
        mask=(meta['route']==r['key'])&(meta['lead']==8)
        cs=meta['center'][mask]
        paths={k:dict(zip(cs,p[mask])) for k,p in poses.items()};args.append((r,paths,split))
    with ProcessPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(one,args)):print(split,i+1,len(args),flush=True)
    if split=='val':
        from collections import defaultdict
        score=defaultdict(lambda:defaultdict(list));control=[]
        for r in rows:
            # GS known-pose control consists of zero motion and a single synchronous frame.
            with np.load(next((ROOT/'images'/r['key']).glob('[0-9]*.npz'))) as z:
                m,_=project(np.zeros((H,6)),z['zc'])
                control.append(float(np.linalg.norm(m-UV,axis=-1).mean()))
            with (folder/(r['key']+'.csv')).open() as f:
                for rec in csv.DictReader(f):
                    if rec['path']=='best' and rec['depth']=='stereo':score[rec['method']][r['id']].append(float(rec['error']))
        score={k:float(np.mean([np.mean(v) for v in group.values()])) for k,group in score.items()}
        sel=dict(top3=sorted(RS,key=score.get)[:3],score=score,GScontrol=control,threshold=max(.10,float(np.quantile(control,.95))))
        target=folder.parent/'selection.json'
        if target.exists():assert sel==json.loads(target.read_text())
        else:target.write_text(json.dumps(sel,indent=2))
if __name__=='__main__':run(sys.argv[1])
