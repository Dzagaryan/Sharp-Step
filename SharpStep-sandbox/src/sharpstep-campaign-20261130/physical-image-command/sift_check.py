from score import *
from analyze import ci
from scipy.spatial import cKDTree
def geom(pa,pb,k,d):
    if len(pa)<8:return np.zeros(len(pa),bool)
    a,b=[cv2.fisheye.undistortPoints(p[:,None].astype('f8'),k,d).reshape(-1,2)*k[0,0] for p in (pa,pb)]
    cv2.setRNGSeed(13011);h,hm=cv2.findHomography(a,b,cv2.RANSAC,1.4,maxIters=600,confidence=.995)
    cv2.setRNGSeed(13011);f,fm=cv2.findFundamentalMat(a,b,cv2.FM_RANSAC,1.,.995,500)
    ok=np.zeros(len(a),bool)
    for m,mask in ((h,hm),(f,fm)):
        if m is not None and m.shape==(3,3) and np.isfinite(m).all() and mask is not None and mask.sum()>=8:ok|=mask[:,0].astype(bool)
    return ok
def main(tag):
    bind(ordered.index(tag));d=load(tag,'pre50')
    img=np.load(P/'working-rgb'/(tag+'.npy'),mmap_mode='r')
    with np.load(P/'sensors'/(tag+'.npz')) as file:k=file['k'];di=file['d']
    model=pickle.loads((P/'models/pre50.pkl').read_bytes());pp=outputs(d,model)
    det=cv2.SIFT_create(nfeatures=750,contrastThreshold=.015);mat=cv2.BFMatcher()
    cfg=dict(winSize=(15,15),maxLevel=2,criteria=(3,14,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=1e-4);scores={};traces=[]
    for j in range(0,599,10):
        a,b=img[j+1],img[j+2];u,da=det.detectAndCompute(a,None);v,db=det.detectAndCompute(b,None)
        if da is None or db is None or min(len(u),len(v))<2:continue
        one=mat.knnMatch(da,db,k=2);other=mat.knnMatch(db,da,k=2)
        good={(f.trainIdx,f.queryIdx) for f,g in other if f.distance<.78*g.distance}
        pairs=[(f.queryIdx,f.trainIdx) for f,g in one if f.distance<.78*g.distance and (f.queryIdx,f.trainIdx) in good]
        if len(pairs)<8:continue
        qa,qb=np.array([(u[x].pt,v[y].pt) for x,y in pairs],dtype='f4').transpose(1,0,2);geom_ok=geom(qa,qb,k,di)
        has=d['has'][j];dist,ix=cKDTree(d['xy'][j,has]).query(qa);ok=geom_ok&(dist<=3)
        qa,qb,ix=qa[ok],qb[ok],ix[ok]
        if not len(qa):continue
        row=dict(j=j,n=len(qa),M=len(pairs),verified=int(geom_ok.sum()),changed=bool(d['change'][j]));r={}
        for arm in ('last','body','old','current'):
            im=qa+pp[arm][j,has][ix]-d['xy'][j,has][ix];err=np.linalg.norm(im-qb,axis=1);r[arm]=np.minimum(err,20).mean()
            q,st,_=cv2.calcOpticalFlowPyrLK(a,b,qa[:,None],im[:,None].astype('f4').copy(),**cfg);e=np.where(st[:,0]>0,np.linalg.norm(q[:,0]-qb,axis=1),20);r['late_'+arm]=np.minimum(20,e).mean()
        row['loss']=r;traces.append(row)
    write(P/'sift'/(tag+'.json'),traces)
def report():
    rows={t:parse(P/'sift'/(t+'.json')) for t in SPEC['holdout']};out={}
    for group in ('all','changed'):
        r={t:[v for v in x if group=='all' or v['changed']] for t,x in rows.items()}
        s={name:ci([np.mean([w['loss'][name] for w in vs]) for vs in r.values() if vs]) for name in ('body','old','current','late_body','late_old','late_current')}
        diff={p+' vs '+b:ci([np.mean([v['loss'][b]-v['loss'][p] for v in vs]) for vs in r.values() if vs]) for p,b in [('current','body'),('current','old'),('late_current','late_old')]}
        out[group]=dict(windows=[len(z) for z in r.values()],points=[sum(w['n'] for w in vs) for vs in r.values()],methods=s,paired=diff)
    write(P/'sift-results.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as q:list(q.map(main,SPEC['holdout']))
    report()
