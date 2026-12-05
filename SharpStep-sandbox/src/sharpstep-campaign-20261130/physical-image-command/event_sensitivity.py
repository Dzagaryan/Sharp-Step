from event_run import *
from sift_check import geom
from scipy.spatial import cKDTree
def ds_for(tag,mode):
    if mode=='event5':return augment(load(tag,mode),mode)
    PARAMS[mode]=(0,.020);features(tag,mode);d=load(tag,mode)
    # Numerical operator channels, history and trigger remain frozen to the chosen packet.
    ref=augment(load(tag,'event20'),'event20')
    for key in ('history_early','innovation','fake','payload_change','lead','cmd','old','shuf','hascmd','change','after'):
        d[key]=ref[key]
    with np.load(P/'sensors'/(tag+'.npz')) as file:ct=file['cmd_t'];now=file['cam_t'][101:700]
    ev=np.searchsorted(ct,now+.0215,'right').clip(0,len(ct)-1);test=d['valid'];new=np.searchsorted(ct,ct[ev]+.015,'right')-1
    assert np.all(new[test]==ev[test]);return d
def sift(d,p):
    img=np.load(P/'working-rgb'/(d['tag']+'.npy'),mmap_mode='r')
    with np.load(P/'sensors'/(d['tag']+'.npz')) as file:k=file['k'];di=file['d']
    det=cv2.SIFT_create(nfeatures=750,contrastThreshold=.015);mat=cv2.BFMatcher();out=[];cfg=dict(winSize=(15,15),maxLevel=2,criteria=(3,14,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=1e-4)
    for j in np.flatnonzero(d['valid']&(np.arange(599)%10==0)):
        a,b=img[j+1],img[j+2];u,da=det.detectAndCompute(a,None);v,db=det.detectAndCompute(b,None)
        if da is None or db is None or min(len(u),len(v))<2:continue
        one=mat.knnMatch(da,db,k=2);oth=mat.knnMatch(db,da,k=2);good={(f.trainIdx,f.queryIdx) for f,g in oth if f.distance<.78*g.distance};pairs=[(f.queryIdx,f.trainIdx) for f,g in one if f.distance<.78*g.distance and (f.queryIdx,f.trainIdx) in good]
        if len(pairs)<8:continue
        qa,qb=np.array([(u[x].pt,v[y].pt) for x,y in pairs],dtype='f4').transpose(1,0,2);ok=geom(qa,qb,k,di)
        has=d['has'][j];dist,ix=cKDTree(d['xy'][j,has]).query(qa);ok&=dist<=3;qa,qb,ix=qa[ok],qb[ok],ix[ok]
        if not len(qa):continue
        loss={}
        for arm in ('body','prev','current'):
            im=qa+p[arm][j,has][ix]-d['xy'][j,has][ix];loss[arm]=float(np.minimum(20,np.linalg.norm(im-qb,axis=1)).mean())
            q,st,_=cv2.calcOpticalFlowPyrLK(a,b,qa[:,None],im[:,None].astype('f4').copy(),**cfg);error=np.where(st[:,0]>0,np.linalg.norm(q[:,0]-qb,axis=1),20);loss['late_rgb_'+arm]=float(np.minimum(20,error).mean())
        out.append(dict(j=int(j),n=len(qa),values=loss,change=d['change'][j],payload_change=d['payload_change'][j]))
    return out
def one(tag):
    bind(ordered.index(tag));bank=pickle.loads((E/'models.pkl').read_bytes());rows={}
    for mode in ('event5','event20fast'):
        d=ds_for(tag,mode);p={};s={}
        for k in ('prev','body','current'):
            aa=bank[k].predict(x(d,k)).reshape(599,8,2);p[k]=d['xy']+d['base']+np.einsum('tni,tij->tnj',d['basis'],aa);s[k]=errors(d,p[k])[0]
        if mode=='event5':write(E/'SIFT-points'/(tag+'.json'),sift(d,p));continue
        for g,cond in [('all',d['valid']),('changed_message',d['valid']&d['payload_change']),('prior_250_change',d['valid']&d['change'])]:
            rows[g]=dict(n=int(cond.sum()),points=int(d['mask'][cond].sum()),values={k:float(v[cond].mean()) if cond.any() else None for k,v in s.items()})
    write(E/'asymmetric'/(tag+'.json'),rows)
def summary():
    out={};tags=list(SPEC['holdout'])
    for k in ('asymmetric','SIFT-points'):
        rs=[parse(E/k/(tag+'.json')) for tag in tags];out[k]={}
        for g in ('all','changed_message','prior_250_change'):
            if k=='asymmetric':b=[d[g] for d in rs]
            else:
                key={'changed_message':'payload_change','prior_250_change':'change','all':None}[g];b=[]
                for rr in rs:
                    rr=[v for v in rr if key is None or v[key]]
                    b.append(dict(n=len(rr),points=sum(v['n'] for v in rr),values={k:np.mean([v['values'][k] for v in rr]) if rr else None for k in ('current','prev','body','late_rgb_current','late_rgb_prev')}))
            pairs=[('current','prev'),('current','body')]+([('late_rgb_current','late_rgb_prev')] if k=='SIFT-points' else [])
            out[k][g]=dict(N=[v['n'] for v in b],points=[v['points'] for v in b],diff={who+' vs '+ref:ci([v['values'][ref]-v['values'][who] if v['n'] else None for v in b]) for who,ref in pairs})
    write(E/'sensitivity.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as q:list(q.map(one,SPEC['holdout']))
    summary()
