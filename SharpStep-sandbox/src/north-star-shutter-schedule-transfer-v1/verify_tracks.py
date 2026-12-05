"""Second endpoint implementation directly from per-frame physical camera poses and decoded RGB."""
import argparse,json,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent
P=H.parent/'north-star-preview-shape-confirm-v1'
def rd(x):return json.loads(x.read_text())
def check(job):
    spec,w,cpu=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    b=H/w/'images'/spec['clip_id'];gt=np.load(b/'sharp.npy');depth=np.load(b/'depth-window.npy');ids=np.load(b/'id.npy')
    original=rd(H/'scores'/w/(spec['clip_id']+'.json'))['m']
    sources=rd(H/w/(w+'-support.json'))[spec['family']]['points']
    f=spec['first_frame'];sl=slice(f,f+12)
    with np.load(P/'physical'/spec['clip_id']/'shutter-poses.npz') as z:
        pos=z['center_position'][sl];rot=Rotation.from_quat(z['center_orientation'][sl][:,[1,2,3,0]]).as_matrix()
    def gray(p):return [cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in p]
    gg=gray(gt);good=np.zeros((216,384),'u1');good[9:-9,9:-9]=255;good[depth[0]>1]=0
    hits=cv2.goodFeaturesToTrack(gg[0],96,.02,6,mask=good)
    base=hits[:,0] if hits is not None else np.zeros((0,2),dtype='f4');x,y=base.round().astype(int).T
    rel=np.c_[np.ones(len(x)),(191.5-base[:,0])/276,(107.5-base[:,1])/276]*depth[0,y,x,None]
    # In numpy float32 arithmetic on coordinates can make world differences ~1e-8. Match the pinhole double.
    rel=np.column_stack((np.ones(len(x)),(np.array([191.5,107.5])-base)/276))*depth[0,y,x,None]
    world=pos[0]+rel@rot[0].T
    pts=[];visible=np.ones(len(x),bool);same=np.ones(len(x),bool)
    for i in range(12):
        local=(world-pos[i])@rot[i];z=local[:,0];uv=np.array([191.5,107.5])-276*local[:,1:]/np.maximum(.1,z[:,None])
        xx,yy=np.rint(uv).astype(int).T;inside=(xx>=8)&(xx<376)&(yy>=8)&(yy<208)&(z>.1)
        idx=(yy.clip(0,215),xx.clip(0,383));visible &=inside&(np.abs(depth[i][idx]-z)<=.035+.03*z);same&=ids[i][idx]==ids[0,y,x]
        pts.append(uv)
    pts=np.asarray(pts,dtype='f4')
    def flow(g,t):
        if not t.shape[1]:return np.zeros(0,bool),np.empty(0,dtype='f4')
        pix=t[0,:,None].copy();live=np.ones(len(pix),bool);kept=live.copy();last=None
        opts=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_COUNT+cv2.TERM_CRITERIA_EPS,24,.002))
        for j in range(1,12):
            if not live.any():
                last=np.full(len(pix),2.,'f4');continue
            fut,a,_=cv2.calcOpticalFlowPyrLK(g[j-1],g[j],pix,None,**opts)
            rev,b,_=cv2.calcOpticalFlowPyrLK(g[j],g[j-1],fut,None,**opts)
            live &= (a[:,0]!=0)&(b[:,0]!=0)&(np.sqrt(np.sum((rev[:,0]-pix[:,0])**2,axis=-1))<=2)
            dist=np.linalg.norm(fut[:,0]-t[j],axis=-1)
            kept &= live&(dist<=1.5)
            last=np.where(live,np.minimum(dist/2,2.),2.);pix=fut
        return kept,last
    sp=np.zeros(len(x),bool)
    for q in sources:
        sp[q['id']]=True
        np.testing.assert_allclose(world[q['id']],q['xyz'],atol=1e-12,rtol=0)
    assert np.all((visible&same)[sp])
    groups=dict(own=(pts[:,visible],flow(gg,pts[:,visible])[0]),common=(pts[:,visible&same],sp[visible&same]))
    count=0;det=0;pe=0.;ge=0.
    with np.load(H/'output'/w/(spec['clip_id']+'.npz')) as pics:
        for key in pics:
            gf=gray(pics[key]);ref=original[key]
            for m,(tr,use) in groups.items():
                kt,err=flow(gf,tr)
                assert ref[m]['eligible']==int(use.sum()) and ref[m]['retained']==int(kt[use].sum())
                if use.any():
                    delta=abs(ref[m]['epe']-float(err[use].mean(dtype='f8')));ge=max(ge,delta);assert delta<1e-7
                else:assert ref[m]['epe'] is None
                count+=1
            for kind,margin in [('full',0),('crop8',8)]:
                q=[]
                for inp,target in zip(pics[key],gt):
                    if margin:inp=inp[8:-8,8:-8];target=target[8:-8,8:-8]
                    mse=cv2.norm(inp,target,cv2.NORM_L2SQR)/inp.size;q.append(10*np.log10(255**2/mse))
                delta=abs(np.mean(q)-ref['photo'][kind]);pe=max(pe,float(delta));assert delta<1e-10
                det+=1
    return dict(metrics=count,photometry=det,max_epe_error=ge,max_db_error=pe)
if __name__=='__main__':
    d=rd(P/'design.json');cs=[2,4,6,12,14,16,18]
    with ProcessPoolExecutor(len(cs)) as ex:vv=list(ex.map(check,[(s,w,cs[i%len(cs)]) for w in ('natural','board') for i,s in enumerate(d['clips'])]))
    cd=dict(route_scenes=len(vv),endpoint_conditions=sum(i['metrics'] for i in vv),photometric_conditions=sum(i['photometry'] for i in vv),
            maximum_epe_discrepancy=max(i['max_epe_error'] for i in vv),maximum_db_discrepancy=max(i['max_db_error'] for i in vv))
    (H/'verification-tracks.json').write_text(json.dumps(cd,indent=2)+'\n')
