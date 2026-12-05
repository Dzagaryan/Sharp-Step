from sensor import *
import pickle,time
from landmarks import project
HORIZ=(20,50);ARMS=('sensor','current','stale','swap','zero')
def checksum(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def windows(split):return [w for w in read(H/'design.json')['windows'] if w['split']==split]
def optic(p,K,angle,h,tcoef,lcoef,corr=None):
    if not len(p['xyz']):return p['uv'].copy()
    ratio=.001*h/p['dt'];shift=tcoef*p['translation']*ratio
    if corr is not None:shift=shift+corr[:3];angle=angle+corr[3:]
    return p['uv']+project(K,R.from_rotvec(angle).inv().apply(p['xyz']-shift))-project(K,p['xyz'])+lcoef*p['local']*ratio
def visual(p,K,h):
    ratio=.001*h/p['dt'];uv=p['uv'];ind=uv+p['flow']*ratio
    rigid=optic(p,K,p['prior']*ratio,h,1,0);loc=np.where(p['good'][:,None],ind,rigid)
    return dict(hold=uv,individual=ind,accel=ind+.5*.001*h*p['dv'],rigid=rigid,mix=(rigid+loc)*.5)
def framebanks(split,d,k,models):
    ws=windows(split);times=np.array([w['t'][2] for w in ws]);clock=np.array([w['clock'] for w in ws]);f=feats(d,clock)
    frames=[]
    for w in ws:
        j=w['j'];p=dict(np.load(H/'observations'/split/f'{j}.npz'));labels=dict(np.load(H/'labels'/split/f'{j}.npz'))
        frames.append((w,p,labels))
    fv={**f,'x':np.column_stack([f['x'],[p['visual'] for w,p,l in frames]])}
    rot={}
    for h in HORIZ:
        held=exact(d,times,h,clock-.0025);rot[h]={'held':held}
        for m in ARMS:
            model=models[h,m if m in ('current','sensor','stale') else 'current']
            rot[h][m]=held+predict(model,designmat(f,m))
        rot[h]['late']=exact(d,times,h,times+h*.001-.0025);rot[h]['truth']=actual(d,times,h)
    return frames,f,fv,rot
def err(x,y):
    if len(y):return (.4*np.linalg.norm(x-y,axis=1))
    return np.empty(0)
def theta(p,l,k,h,a,coef):
    ids=l[f'{h}_ids'];y=l[f'{h}_observed']
    if len(ids)<4:return None
    scale=np.array([.025,.025,.025,.028,.028,.028]);center=optic(p,k,a,h,*coef)[ids];dif=(y-center).ravel()
    J=np.stack([((optic(p,k,a,h,*coef,corr=v*1e-4)[ids]-center)*1e4).ravel() for v in np.diag(scale)],axis=1)
    w=np.ones(len(dif))
    for _ in range(2):
        N=J.T@(w[:,None]*J);N.flat[::7]+=.09*len(ids)
        u=np.linalg.solve(N,J.T@(w*dif));w=1/np.maximum(np.linalg.norm((J@u-dif).reshape(-1,2),axis=1),1).repeat(2)
    return np.clip(u*scale,-.10,.10)
def config():
    d,k=source_data();ang,meta=fit_angular(d);tr=framebanks('train',d,k,ang);va=framebanks('val',d,k,ang);picked={};direct={}
    for h in HORIZ:
        def score(co,option='sensor',M=None):
            rr=[]
            if M is not None:cor=predict(M,designmat(va[2],option))
            for i,(w,p,l) in enumerate(va[0]):
                ids=l[f'{h}_ids'];y=l[f'{h}_observed']
                if len(ids):
                    u=optic(p,k,va[3][h][option if M is None else 'held'][i],h,*co,corr=None if M is None else cor[i]);rr.append(err(u[ids],y).mean())
            return float(np.mean(rr))
        grid=[(a,b) for a in (0.,.5,1.) for b in (0.,.5,1.)];allv=[score(co) for co in grid];coef=grid[int(np.argmin(allv))]
        target=[];valid=[]
        for i,(w,p,l) in enumerate(tr[0]):
            y=theta(p,l,k,h,tr[3][h]['held'][i],coef)
            if y is not None:target.append(y);valid.append(i)
        target=np.stack(target);cov={}
        for lam in (.01,.03,.1,.3):
            M=fit(designmat(tr[2],'sensor')[valid],target,lam);cov[lam]=score(coef,'sensor',M)
        lbest=min(cov,key=cov.get)
        for arm in ('sensor','current','stale'):direct[h,arm]=fit(designmat(tr[2],arm)[valid],target,lbest)
        picked[h]=dict(coeff=coef,geometry_scores=dict(zip([str(t) for t in grid],allv)),direct_reg=lbest,direct_train_windows=len(target),direct_val_scores=cov)
    dest=H/'parameters.pkl';dest.write_bytes(pickle.dumps((ang,direct),protocol=4))
    write(H/'FROZEN.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),sha=checksum(dest),source={f:checksum(H/f) for f in ('bank.py','sensor.py','points.py','experiment.py','PROTOCOL.md','IMPLEMENTATION.md','design.json')},angular=meta,selection=picked))
def run():
    frozen=read(H/'FROZEN.json');assert checksum(H/'parameters.pkl')==frozen['sha'] and all(checksum(H/f)==x for f,x in frozen['source'].items())
    ang,direct=pickle.loads((H/'parameters.pkl').read_bytes());d,k=source_data();fs,ff,fv,rot=framebanks('test',d,k,ang)
    assert (ff['max_sensor_stamp']<=np.array([w['clock'] for w,p,l in fs])-.0025+1e-12).all()
    for h in HORIZ:
        co=frozen['selection'][str(h)]['coeff'];cor={m:predict(direct[h,m if m in ('sensor','current','stale') else 'current'],designmat(fv,m)) for m in ARMS}
        folder=H/'traces'/str(h);folder.mkdir(parents=True,exist_ok=True)
        for i,(w,p,l) in enumerate(fs):
            ids=l[f'{h}_ids'];y=l[f'{h}_observed'];v=visual(p,k,h)
            for m in ARMS+('held','late'):
                v['angular_'+m]=optic(p,k,rot[h][m][i],h,*co)
            for m in ARMS:v['pixel_'+m]=optic(p,k,rot[h]['held'][i],h,*co,corr=cor[m][i])
            count=len(p['uv']);mask=np.zeros(count,bool);mask[ids]=True
            np.savez_compressed(folder/f'{w["j"]}.npz',uv=p['uv'],verified=ids,observed=y,geometry=l[f'{h}_geometric'],ncycle=l[f'{h}_cycle'],poseok=l[f'{h}_poseok'],n_donor=p['n_donor'],true_angle=rot[h]['truth'][i],**{f'angle_{s}':rot[h][s][i] for s in ARMS+('late','held')},**{f'pred_{s}':x for s,x in v.items()},times=[w['t'][2],w['clock'],ff['max_sensor_stamp'][i],w['t'][2]+h*.001,w['t'][3 if h==20 else 4]],ages=ff['age'][i],motor_changed=np.linalg.norm(ff['current'][i,:12])>0)
if __name__=='__main__':config() if sys.argv[1]=='train' else run()
