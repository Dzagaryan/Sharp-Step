"""Truth-only aperture quadrature and common-plane scoring in a fixed reference orientation."""
import numpy as np
from mount import mount_matrix
FOCAL=138.;EDGE=np.array([95.5,53.5])
def rays(width,height,nx,ny):
    x,y=np.meshgrid(np.linspace(-width,width,nx),np.linspace(-height,height,ny))
    return np.stack((np.ones(x.size),-x.ravel()/FOCAL,-y.ravel()/FOCAL),axis=-1)
INNER=rays(45.,23.,9,7);WIDE=rays(EDGE[0],EDGE[1],25,15)
# Corners of scaled rectangles. The continuous endpoint bound below uses linear perspective inequalities.
CORNERS=rays(*EDGE,2,2)
def project(local):return -FOCAL*local[...,1:]/local[...,:1]
def tocam(w,p,r):return (w[None,None]-p[:,:,None,:])@r
def scores(obj,centers=None,ms=20):
    cs=obj.centers if centers is None else centers;time=cs[:,None]+(np.arange(48)[None,:]+.5-24)*ms/(48*1000)
    px,rx=obj.native(time);pc,rc=obj.native(cs);pr,rr=pc[0],rc[0]
    return dict(times=time,cs=cs,p=px,r=rx,pc=pc,rc=rc,pr=pr,rr=rr)
def optics(g,obj,angles,plant,depth=1.,ideal=False,extra=False):
    rt=g['r'];pc=g['pc'];p=g['p'];rc=g['rc'];pr=g['pr'];rr=g['rr']
    if ideal:
        rt=np.broadcast_to(rr,rt.shape);rc=np.broadcast_to(rr,rc.shape)
    elif angles is not None:
        q=mount_matrix(g['times'],obj.t,angles);qc=mount_matrix(g['cs'],obj.t,angles)
        rnew=rt@q;rcnew=rc@qc
        lever=plant['lever']
        if lever:
            p=p+lever*(rnew[...,0]-rt[...,0]);pc=pc+lever*(rcnew[...,0]-rc[...,0])
        rt,rc=rnew,rcnew
    dist=float(depth);refplane=pr+dist*rr[:,0]
    def points(ray):return pr+dist*(ray@rr.T)
    local=tocam(points(INNER),p,rt);uv_raw=project(local)
    inner=(local[...,0]>0)&(np.abs(uv_raw)<=EDGE).all(-1)
    worlddir=local@np.swapaxes(rc[:,None],-1,-2)
    denom=worlddir@rr[:,0];lam=((refplane-pc)@rr[:,0])[:,None,None]/denom
    warped=(pc[:,None,None,:]+lam[...,None]*worlddir-pr)@rr
    uv=project(warped);d=uv-uv.mean(axis=1,keepdims=True)
    sq=(d*d).sum(axis=-1);rms=np.sqrt(sq.mean(axis=(1,2)))
    mtf=np.abs(np.exp(1j*2*np.pi*.25*d).mean(axis=1))
    # Exact maximum supported centered rectangular crop at all subframes for these static planes.
    center=tocam(points(np.array([[1.,0,0]])),p,rt)
    delta=tocam(points(CORNERS),p,rt)-center
    bound=np.ones(len(rms))
    for k in (1,2):
        for sign in (-1,1):
            margin=EDGE[k-1]*center[...,0]+sign*FOCAL*center[...,k]
            slope=EDGE[k-1]*delta[...,0]+sign*FOCAL*delta[...,k]
            allowed=np.where(margin<0.,0.,np.where(slope<0.,margin/np.maximum(-slope,1e-12),np.inf))
            bound=np.minimum(bound,np.min(allowed,axis=(1,2)))
    out=dict(rms=rms,mtf=mtf.mean(axis=(1,2)),mtf2=(mtf**2).mean(axis=(1,2)),crop=bound.clip(0,1)**2,inner=inner.all(1).mean(1))
    if extra:
        wide=tocam(points(WIDE),p,rt);valid=(wide[...,0]>0)&(np.abs(project(wide))<=EDGE).all(-1)
        out['supported']=valid.all(1).mean(1)
    return out
