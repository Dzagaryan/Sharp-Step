"""Intersection of the exposure footprints on a reference plane; includes exact polygon area."""
from diagnostic import *
from numba import njit
@njit(cache=True)
def polygon_area(coefs):
    v=np.empty((260,2));temp=np.empty_like(v)
    v[0]=[-1,-1];v[1]=[1,-1];v[2]=[1,1];v[3]=[-1,1];n=4
    for h in coefs:
        if n==0:return 0.
        m=0
        for j in range(n):
            x0,y0=v[(j+n-1)%n];x1,y1=v[j]
            f0=h[0]+h[1]*x0+h[2]*y0;f1=h[0]+h[1]*x1+h[2]*y1
            keep0=f0>=-1e-9;keep1=f1>=-1e-9
            if keep0!=keep1:
                a=f0/(f0-f1);temp[m,0]=x0+a*(x1-x0);temp[m,1]=y0+a*(y1-y0);m+=1
            if keep1:temp[m,0]=x1;temp[m,1]=y1;m+=1
        n=m;v,temp=temp,v
    area=0.
    for j in range(n):area+=v[j,0]*v[(j+1)%n,1]-v[(j+1)%n,0]*v[j,1]
    return np.abs(area)/8.
def exact(case,g,angles,dep,ideal=False):
    rt=g['r'];rc=g['rc'];pr=g['pr'];rr=g['rr'];pc=g['pc'];p=g['p']
    if ideal:rt=np.broadcast_to(rr,rt.shape);rc=np.broadcast_to(rr,rc.shape)
    elif angles is not None:
        rt=rt@mount_matrix(g['times'],case.t,angles);rc=rc@mount_matrix(g['cs'],case.t,angles)
    center=pr+dep*rr[:,0]
    coef0=np.einsum('ftj,ftji->fti',center-p,rt)
    coefx=(-dep*EDGE[0]/FOCAL*rr[:,1])@rt
    coefy=(-dep*EDGE[1]/FOCAL*rr[:,2])@rt
    coeffs=np.stack((coef0,coefx,coefy),axis=-2)
    h=np.stack([coeffs[...,0],EDGE[0]*coeffs[...,0]+FOCAL*coeffs[...,1],EDGE[0]*coeffs[...,0]-FOCAL*coeffs[...,1],
                EDGE[1]*coeffs[...,0]+FOCAL*coeffs[...,2],EDGE[1]*coeffs[...,0]-FOCAL*coeffs[...,2]],axis=-2)
    fov=[polygon_area(z.reshape(-1,3)) for z in h]
    local=tocam(pr+dep*(INNER@rr.T),p,rt);uv_raw=project(local)
    inner=((local[...,0]>0)&(np.abs(uv_raw)<=EDGE+1e-8).all(-1)).all(1)
    worlddir=local@np.swapaxes(rc[:,None],-1,-2);n=rr[:,0]
    scale=((center-pc)@n)[:,None,None]/(worlddir@n)
    uv=project((pc[:,None,None,:]+scale[...,None]*worlddir-pr)@rr)
    sq=np.mean(np.sum((uv-uv.mean(1,keepdims=True))**2,axis=-1),axis=1)
    return np.array(fov),inner,sq
def run(lane,n):
    for k,(sp,peers) in enumerate(cases(DEV)):
        if k%n!=lane:continue
        dst=HERE/'field'/f"{sp['clip_id']}.json"
        if dst.exists():continue
        case=Case(DEV,sp,peers);g=scores(case);ans=[];act=[]
        for tag,p in CONFIGS.items():
            modes={'feedback':case.run('sensor',None,0.,'correct',p)[0],'fixed':None}
            for w in [.25,.5,1.]:modes['learned'+str(w)]=case.run('sensor','learned',w,'correct',p)[0]
            for z in ('plain','now'):modes[z]=case.run('sensor',z,1.,'correct',p)[0]
            for dep in ((1.,.35,3.,1e8) if tag=='main' else (1.,)):
                aa={**modes,'ideal2_inf':get_oracle(case,g),'ideal2_center_depth':get_oracle(case,g,dep),'ideal3_inf':None}
                vals={method:exact(case,g,mount,dep,method=='ideal3_inf') for method,mount in aa.items()}
                same=np.logical_and.reduce([v[1] for v in vals.values()]);assert same.any(axis=1).all()
                for method,(area,mask,sq) in vals.items():
                    orig=optics(g,case,aa[method],p,dep,ideal=method=='ideal3_inf')
                    assert np.max(np.abs(np.sqrt(sq.mean(1))-orig['rms']))<1e-7
                    if dep==1e8 and method=='ideal3_inf':assert np.min(area)>.9999999
                    for i in range(len(area)):
                        ans.append(dict(profile=tag,depth=dep,method=method,frame=i,exact_area=area[i],
                            common_inner=float(same[i].mean()),common_rms=float(np.sqrt(sq[i,same[i]].mean()))))
                # Feasible actuator envelope / cost of alternative ideal static-point tracking.
                for name,mt in [('feedback',modes['feedback']),('ideal2_center_depth',aa['ideal2_center_depth'])]:
                    idx=(case.t>=g['cs'][0]-.01)&(case.t<=g['cs'][-1]+.01)
                    vel=np.gradient(np.rad2deg(mt),.001,axis=0);acc=np.gradient(vel,.001,axis=0)
                    act.append(dict(profile=tag,depth=dep,method=name,peak_speed_deg_s=float(np.max(abs(vel[idx]))),
                        peak_acc_deg_s2=float(np.max(abs(acc[idx]))),peak_angle_deg=float(np.max(abs(np.rad2deg(mt[idx]))))))
        write(dst,dict(family=sp['family'],rows=ans,act=act))
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
