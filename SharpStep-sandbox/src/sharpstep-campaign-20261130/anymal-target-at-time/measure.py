"""Offline evaluator. History-only operation and future-only confirmation are separate."""
import json
import sys
import tarfile
import cv2
import numpy as np
from inputs import HERE,CACHE,SPEC,inputs,packet,images


def lk(a,b,p):
    if not len(p):
        return p.copy(), np.empty(0,bool)
    xyz=np.float32(p).reshape(-1,1,2)
    params=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,xyz,None,**params)
    back,bok,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**params)
    q=q[:,0].astype(float)
    good=(ok[:,0]!=0)&(bok[:,0]!=0)&(np.linalg.norm(back[:,0]-p,axis=1)<=.8)
    good&=(q[:,0]>=4)&(q[:,0]<476)&(q[:,1]>=4)&(q[:,1]<316)
    return q,good


def features(im,sift):
    kp,d=sift.detectAndCompute(im,None)
    p=np.array([k.pt for k in kp],float).reshape(-1,2)
    return p,d,np.array([k.response for k in kp])


def central(p):
    return (4*p[:,1]+1.5>=320)&(4*p[:,1]+1.5<=960)


def select(allp,response):
    indices=np.flatnonzero(central(allp)&(allp[:,0]>=10)&(allp[:,0]<470))
    seen={}; out=[]
    for i in indices[np.argsort(-response[indices],kind='stable')]:
        x,y=allp[i]
        cell=(int(x//80),int((y-79.625)//40))
        if seen.get(cell,0)>=3:
            continue
        if out and np.min(np.linalg.norm(allp[out]-[x,y],axis=1))<5:
            continue
        out.append(i)
        seen[cell]=seen.get(cell,0)+1
    return np.array(out,dtype=int)


def mutual(D,E):
    if D is None or E is None or min(len(D),len(E))<2:
        return {}
    bf=cv2.BFMatcher()
    def match(a,b):
        return {m.queryIdx:m.trainIdx for m,n in bf.knnMatch(a,b,k=2) if m.distance<.8*n.distance}
    f,b=match(D,E),match(E,D)
    return {i:j for i,j in f.items() if b.get(j)==i}


def global_flow(a,b,p,duration):
    pts=cv2.goodFeaturesToTrack(a,350,.008,7,blockSize=5)
    if pts is None or len(pts)<12:
        return np.zeros_like(p)
    old=pts[:,0]; q,ok=lk(a,b,old)
    if ok.sum()<12:
        return np.zeros_like(p)
    H,inl=cv2.findHomography(old[ok],q[ok],cv2.RANSAC,2)
    if H is None or inl.sum()<12:
        return np.zeros_like(p)
    return (cv2.perspectiveTransform(p[:,None],H)[:,0]-p)/duration


def history(ims,p,ts,integration):
    prev,ok=lk(ims[2],ims[1],p)
    older,ok2=lk(ims[1],ims[0],prev)
    gf=global_flow(ims[1],ims[2],p,ts[2]-ts[1])
    # Row-specific observation times in the captured history.
    d1=ts[2]-ts[1]+(p[:,1]-prev[:,1])*.0001
    d2=ts[1]-ts[0]+(prev[:,1]-older[:,1])*.0001
    recent=gf.copy()
    recent[ok]=(p[ok]-prev[ok])/d1[ok,None]
    old=recent.copy()
    use=ok&ok2
    old[use]=(prev[use]-older[use])/d2[use,None]
    rotback=integration.transport(p,ts[2],ts[1])
    rotational=(p-rotback)/(ts[2]-ts[1]+(p[:,1]-rotback[:,1])*.0001)[:,None]
    return gf,recent,.5*(old+recent),recent-rotational


def prediction(ims,p,ts,integration):
    t0=ts[-1]; T=t0+.100
    gf,v,avg,res=history(ims,p,ts,integration)
    gyro=integration.transport(p,t0,T)
    preds={'hold':p,'pure':gyro}
    for a in [0,.25,.5,.75,1,1.25]:
        for kind,base,velocity in [('vel',p,v),('smooth',p,avg),('hom',p,gf),('fusion',gyro,res)]:
            # Solve the small row-time correction analytically for constant image velocity.
            scaled=a*velocity
            delta=(.1+(base[:,1]-p[:,1])*.0001)/(1-scaled[:,1]*.0001)
            preds[f'{kind}{a:g}']=base+delta[:,None]*scaled
    return preds


def label(ims,now,ids,sift):
    p,d,_=now; p1,e,_=features(ims[1],sift); _,f,_=features(ims[2],sift)
    m01,m12,m20=mutual(d,e),mutual(e,f),mutual(f,d)
    closed=np.array([i in m01 and m01[i] in m12 and m20.get(m12[m01[i]])==i for i in ids],bool)
    ids0=np.flatnonzero(closed)
    desc=p1[[m01[i] for i in ids[closed]]]
    q,ok=lk(ims[0],ims[1],p[ids[closed]])
    agree=ok&(np.linalg.norm(q-desc,axis=1)<=1.5)
    within=agree&central(q)
    return ids0[within],q[within],desc[within],dict(closed=int(closed.sum()),fb=int(ok.sum()),
        agree=int(agree.sum()),verified=int(within.sum()))


def one(tag):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(31)
    sift=cv2.SIFT_create(nfeatures=650)
    inp=inputs(tag)
    axes=np.array(json.loads((HERE/'calibration.json').read_text())['body_to_camera'])
    rows=[]
    with tarfile.open(CACHE/tag/'hdr_frames.tar') as arc:
        for j in range(106,697,10):
            ids=np.arange(j-2,j+3)
            ts=inp['cam'][ids]
            t0=ts[2]; T=t0+.1
            rec=dict(j=j,t0=float(t0),time_error_ms=float(1000*(ts[3]-T)),eligible=False)
            rows.append(rec)
            if not (np.all(np.diff(inp['seq'][ids])==1) and np.all(np.abs(np.diff(ts)-.1)<=.01)):
                rec['omit']='camera_gap'; continue
            ims=images(arc,ids)
            now=features(ims[2],sift)
            selected=select(now[0],now[2])
            rec['selected']=len(selected)
            if not len(selected):
                rec['omit']='no_points'; continue
            p=now[0][selected]
            try:
                full=packet(inp,t0,T-.010,axes)
                early=packet(inp,t0,t0-.010,axes)
                stim=packet(inp,t0,T+.012,np.eye(3),stim=True)
            except ValueError:
                rec['omit']='sensor_gap';continue
            # The operational predictions have been materialized before the future label is evaluated.
            preds=prediction(ims[:3],p,ts[:3],full)
            old=prediction(ims[:3],p,ts[:3],early)
            rf=full.orientation(t0).inv()*full.orientation(T)
            rs=stim.orientation(t0).inv()*stim.orientation(T)
            ang=lambda r:float(np.rad2deg(r.magnitude()[0]))
            rec.update(eligible=True,age_ms=float(1000*(T-full.t[-1])),
                       reference_angle=ang(rs),gyro_ref_error=ang(rs.inv()*rf),gyro_inverse_error=ang(rs*rf))
            ix,q,desc,counts=label(ims[2:],now,selected,sift)
            rec.update(counts)
            if not len(ix):
                continue
            actual_rows=ts[3]+(q[:,1]-(640-1.5)/4)*.0001
            rec['min_actual_row_lead_ms']=float((actual_rows.min()-full.t[-1])*1000)
            assert rec['min_actual_row_lead_ms']>0
            dist=lambda a,b:(np.linalg.norm(a-b,axis=1)*.4).tolist()
            rec['errors']={k:dist(q,v[ix]) for k,v in preds.items()}
            rec['descriptor_errors']={k:dist(desc,v[ix]) for k,v in preds.items()}
            rec['early_errors']={k:dist(q,old[k][ix]) for k in ['pure',*[a for a in old if a.startswith('fusion')]]}
            rec['label_discrepancy']=dist(desc,q)
    folder=HERE/'routes';folder.mkdir(exist_ok=True)
    (folder/(tag+'.json')).write_text(json.dumps(rows,allow_nan=False)+'\n')


if __name__=='__main__':
    one(sys.argv[1])
