from shared import *
import pickle
OPS=('0','0.5','1','median')
MODES=('all','no_legs','no_accel','gyro_only')
LAM=(.03,.1,.3,1.)
def target(p,idx,y,baseuv,K):
    if len(idx)<4:return None
    B=spatial(p,K)[idx];v=y-baseuv[idx];w=np.ones(len(idx))
    for j in range(2):
        N=B.T@(w[:,None]*B);N+=len(idx)*np.diag([.01,.07,.07])
        coef=np.linalg.solve(N,B.T@(w[:,None]*v))
        w=1/np.maximum(np.linalg.norm(B@coef-v,axis=1)/1.5,1)
    return coef.ravel().clip(-60,60)
def packdata(split,d,K,ang):
    ws=windows(split);T=np.array([w['clock'] for w in ws]);f=feats(d,T);rows=[]
    for w in ws:
        j=w['j'];p=dict(np.load(HERE/'records'/split/f'{j}.npz'))
        t=w['t'][2]
        rows.append((w,p,{h:fastheld(d,t,w['clock'],h) for h in (20,50)}))
    fv={**f,'x':np.column_stack([f['x'],[p['visual'] for w,p,a in rows]])}
    return rows,f,fv
def score(pred,rows,h):
    scores=[]
    for u,(w,p,a) in zip(pred,rows):
        ids=p['ids'+str(h)]
        if len(ids):scores.append(err(u[ids],p['obs'+str(h)]).mean())
    return float(np.mean(scores)) if scores else 1e5
def main():
    d,K=source_data()
    with (BASE/'parameters.pkl').open('rb') as fil:ang,old_direct=pickle.load(fil)
    tr,ft,vt=packdata('train',d,K,ang);va,fv,vv=packdata('val',d,K,ang);models={};scoreboard={};picked={}
    for h in (20,50):
        obs={};params={};bm={}
        for op in ('hold','cv')+OPS:
            v=[base(p,K,a[h],h,op) for w,p,a in va]
            obs['simple/'+op]=score(v,va,h);params['simple/'+op]=dict(kind='simple',op=op)
        for op in OPS:
            rr=predict(ang[h,'sensor'],designmat(fv,'sensor'))
            uu=[base(p,K,a[h]+rot,h,op) for (w,p,a),rot in zip(va,rr)]
            obs['angular/'+op]=score(uu,va,h);params['angular/'+op]=dict(kind='angular',op=op)
        for op in OPS:
            bt=[base(p,K,a[h],h,op) for w,p,a in tr];bv=[base(p,K,a[h],h,op) for w,p,a in va]
            B=[spatial(p,K) for w,p,a in va]
            ys=[];keep=[]
            for i,((w,p,a),baseuv) in enumerate(zip(tr,bt)):
                th=target(p,p['ids'+str(h)],p['obs'+str(h)],baseuv,K)
                if th is not None:ys.append(th);keep.append(i)
            ys=np.stack(ys)
            for mode in MODES:
                rt,rv=restrict(vt,mode),restrict(vv,mode)
                for arm in ('sensor','current'):
                    X=designmat(rt,arm)[keep];V=designmat(rv,arm)
                    for lam in LAM:
                        M=fit(X,ys,lam);cor=predict(M,V).reshape(-1,3,2)
                        key='/'.join([arm,mode,op,str(lam)]);obs[key]=score([u+b@c for u,b,c in zip(bv,B,cor)],va,h)
                        params[key]=dict(kind='fit',op=op,mode=mode,arm=arm,lam=lam);bm[key]=M
        sk=min([k for k in obs if not k.startswith('current')],key=obs.get);ck=min([k for k in obs if k.startswith('current')],key=obs.get)
        paired=ck.replace('current/','sensor/');mr=params[ck]
        which={'ordinary':sk,'motor':ck,'paired':paired,'simple':min([k for k in obs if k.startswith(('simple','angular'))],key=obs.get)}
        dest={lbl:(params[k],bm.get(k)) for lbl,k in which.items()};dest['angular_prior']=ang[h,'sensor']
        yt=[];keep=[]
        for i,(w,p,a) in enumerate(tr):
            y=target(p,p['ids'+str(h)],p['obs'+str(h)],base(p,K,a[h],h,mr['op']),K)
            if y is not None:yt.append(y);keep.append(i)
        M=fit(designmat(restrict(vt,mr['mode']),'stale')[keep],np.stack(yt),mr['lam'])
        dest['stale']=({**mr,'arm':'stale'},M)
        dest['swap']=({**mr,'arm':'swap'},bm[ck]);dest['zero']=({**mr,'arm':'zero'},bm[ck])
        pred={}
        for lbl in ('stale','swap','zero'):
            info,m=dest[lbl];cov=predict(m,designmat(restrict(vv,info['mode']),info['arm'])).reshape(-1,3,2)
            us=[base(p,K,a[h],h,info['op'])+spatial(p,K)@c for (w,p,a),c in zip(va,cov)];pred[lbl]=score(us,va,h)
        models[h]=dest;scoreboard[h]=obs
        picked[h]=dict(keys=which,selected_error={a:obs[k] for a,k in which.items()},other=pred,improvement=obs[sk]-obs[ck],direct_training_windows=len(yt))
    mpath=HERE/'parameters.pkl';mpath.write_bytes(pickle.dumps(models,protocol=4))
    write(HERE/'development.json',dict(selection=picked,surface=scoreboard))
    write(HERE/'FROZEN.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),sha=checksum(mpath),parent_sha=checksum(BASE/'parameters.pkl'),selection=picked,source={f:checksum(HERE/f) for f in ('PROTOCOL.md','shared.py','learn_data.py','head.py')}))
    print(picked,flush=True)
class Scorer:
    def __init__(self):
        cfg=read(HERE/'FROZEN.json');assert cfg['sha']==checksum(HERE/'parameters.pkl')
        self.models=pickle.loads((HERE/'parameters.pkl').read_bytes())
    def evaluate(self,p,d,t,T,K):
        f=feats(d,np.array([T]));vis={**f,'x':np.column_stack((f['x'],p['visual'][None]))};result={}
        for h in (20,50):
            angle=fastheld(d,t,T,h);B=spatial(p,K)
            for name,(info,M) in [(k,v) for k,v in self.models[h].items() if k!='angular_prior']:
                a=angle;kind=info['kind']
                if kind=='angular':a=angle+predict(self.models[h]['angular_prior'],designmat(f,'sensor'))[0]
                u=base(p,K,a,h,info['op'])
                if kind=='fit':u=u+B@predict(M,designmat(restrict(vis,info['mode']),info['arm']))[0].reshape(3,2)
                result[f'{h}_{name}']=u
        return result
if __name__=='__main__':main()
