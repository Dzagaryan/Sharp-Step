from diagnostic import *
from pathlib import Path
import cv2
U,V=np.meshgrid(np.arange(64)-31.5,np.arange(36)-17.5)
UV=np.stack((U.ravel(),V.ravel()),-1);DIR=np.column_stack((np.ones(len(UV)),-UV/FOCAL))
FREQ=np.array([[.25,0],[0,.25],[.125,.125],[.0625,-.03125]])
COEF=np.array([[.95,.35,.72],[.34,1.,.51],[.69,.55,.95],[.42,.51,.30]])*.145
def radiance(px):
    s=np.sin(2*np.pi*(px@FREQ.T)+np.array([.3,.8,.2,1.3]))
    return .5+s@COEF
def chart(g,c,ang,dep,ideal=False):
    rt=g['r'];rc=g['rc'];pr=g['pr'];rr=g['rr'];pc=g['pc'];p=g['p']
    if ideal:rt=np.broadcast_to(rr,rt.shape);rc=np.broadcast_to(rr,rc.shape)
    elif ang is not None:
        rt=rt@mount_matrix(g['times'],c.t,ang);rc=rc@mount_matrix(g['cs'],c.t,ang)
    points=pr+dep*(DIR@rr.T);local=(points[None]-pc[:,None])@rc
    # A pixel samples the same sensor-coordinate ray over the entire exposure.
    mask=(np.abs(project(local))<=EDGE).all(-1)&(local[...,0]>0)
    d=local[:,None]@np.swapaxes(rt,-1,-2);n=rr[:,0];lam=((pr+dep*n-p)@n)[:,:,None]/(d@n)
    pos=(p[:,:,None,:]+lam[...,None]*d-pr)@rr;pix=project(pos)
    out=radiance(pix).mean(1)
    return out,mask
def analyze(lane,n):
    for k,(sp,peers) in enumerate(cases(DEV)):
        if k%n!=lane:continue
        dst=HERE/'chart'/f"{sp['clip_id']}.json"
        if dst.exists():continue
        c=Case(DEV,sp,peers);g=scores(c);g8=scores(c,ms=8);g8.update(rr=g['rr'],pr=g['pr'])
        an=c.run('sensor',None,0.,'correct',PLANT)[0];ap=c.run('sensor','learned',1.,'correct',PLANT)[0]
        rows=[]
        for dep in (.35,1.):
            arms={'fixed20':chart(g,c,None,dep),'feedback':chart(g,c,an,dep),'plan1':chart(g,c,ap,dep),
                'ideal2':chart(g,c,get_oracle(c,g,dep),dep),'ideal3':chart(g,c,None,dep,True),'fixed8':chart(g8,c,None,dep)}
            bs=[]
            for j in range(4):
                pg=scores(c,g['cs']+(j-1.5)*.005,5);pg.update(rr=g['rr'],pr=g['pr']);bs.append(chart(pg,c,None,dep))
            arms['burst4x5']=(np.mean([z[0] for z in bs],axis=0),np.all([z[1] for z in bs],axis=0))
            common=np.all([v[1] for v in arms.values()],axis=0)
            ref=radiance(UV);dose={'fixed8':80}
            for label,(img,_) in arms.items():
                for j,q in enumerate(img):
                    ok=common[j];assert ok.any();mse=np.mean((q[ok]-ref[ok])**2);N=dose.get(label,200)
                    noise=np.mean(q[ok])/N+9*(4 if label=='burst4x5' else 1)/N**2
                    rows.append(dict(depth=dep,frame=j,label=label,n=int(ok.sum()),mse=float(mse),noise_mse=float(mse+noise)))
            if k==0 and dep==1.:
                np.savez_compressed(HERE/'chart-example.npz',reference=ref.reshape(36,64,3),mask=common[1].reshape(36,64),
                    **{tag:v[0][1].reshape(36,64,3) for tag,v in arms.items()})
        write(dst,dict(family=sp['family'],clip=sp['clip_id'],rows=rows))
if __name__=='__main__':analyze(int(sys.argv[1]),int(sys.argv[2]))
