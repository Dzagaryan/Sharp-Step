from common import *
GROUP=('all','no_legs','no_accel','gyro_only')
OPS2=('0','0.5')
COMMON=(0.,.5,1.)
def old_angles(d,ws,h,ang):
    times=np.array([v['clock'] for v in ws]);f=feats(d,times);ww=f['w']*h*.001
    return {a:ww+predict(ang[h,a],designmat(f,a)) for a in ('sensor','current','stale')}
def dense_targets(ws,K,angles,h,op):
    ys=[];keep=[]
    for i,w in enumerate(ws):
        j=w['j']
        with np.load(BASE/'observations/train'/f'{j}.npz') as prev,np.load(BASE/'labels/train'/f'{j}.npz') as lab:
            uv=prev['uv'];p=dict(uv=uv,flow=prev['flow'],good=prev['good'],res=prev['local'],dt=float(prev['dt']))
            result=target(p,lab[str(h)+'_ids'],lab[str(h)+'_observed'],base(p,K,angles['sensor'][i],h,op),K)
            if result is not None:ys.append(result);keep.append(i)
    return np.array(keep),np.stack(ys)
def array_score(pred,y,win,coef):
    v=np.sqrt(np.sum((pred-y)**2,axis=1));return float(.4*(v*coef).sum()/len(np.unique(win)))
def refs(rows,h,K):
    idw=[];y=[];B=[];weights=[]
    for i,(w,p,a) in enumerate(rows):
        ids=p['ids'+str(h)]
        if len(ids):
            idw.extend([i]*len(ids));y.append(p['obs'+str(h)]);B.append(spatial(p,K)[ids]);weights.extend([1./len(ids)]*len(ids))
    return np.array(idw),np.concatenate(y),np.concatenate(B),np.array(weights)
def mapbase(rows,h,K,arr,op):
    return np.concatenate([base(p,K,r,h,op)[p['ids'+str(h)]] for (w,p,a),r in zip(rows,arr)])
def key(arm,mode,op,lam,alpha):
    return '/'.join(map(str,[arm,mode,op,lam,alpha]))
def main():
    d,K=source_data();ws=windows('train')
    with (BASE/'parameters.pkl').open('rb') as fil:ang,_=pickle.load(fil)
    tr,ft,vt=packdata('train',d,K,ang);models={};scores={};selections={}
    folds=np.array([int((w['clock']-ws[0]['clock'])//12) for w in ws])
    for h in (20,50):
        rot=old_angles(d,ws,h,ang);ix,y,B,wei=refs(tr,h,K);allscore={};specs={}
        for arm in ('sensor','current'):
            for op in OPS2:
                pred=mapbase(tr,h,K,rot[arm],op);name='angle/'+arm+'/'+op
                allscore[name]=array_score(pred,y,ix,wei);specs[name]=dict(kind='angle',arm=arm,op=op)
        for op in ('hold','cv','0','0.5','median'):
            helda=ft['w']*h*.001;name='simple/'+op;allscore[name]=array_score(mapbase(tr,h,K,helda,op),y,ix,wei);specs[name]=dict(kind='simple',op=op)
        D={}
        for op in OPS2:
            vv=mapbase(tr,h,K,rot['sensor'],op)
            keep,Y=dense_targets(ws,K,rot,h,op);D[op]=keep,Y
            for mode in GROUP:
                ife=restrict(vt,mode);X={arm:designmat(ife,arm) for arm in ('sensor','current')}
                for lam in LAM:
                    rr={}
                    for arm in X:
                        val=np.zeros((len(ws),6))
                        for fld in np.unique(folds):
                            i0=keep[folds[keep]!=fld];j0=(folds[keep]!=fld);i1=np.flatnonzero(folds==fld)
                            mm=fit(X[arm][i0],Y[j0],lam);val[i1]=predict(mm,X[arm][i1])
                        rr[arm]=np.einsum('ij,ijk->ik',B,val[ix].reshape(-1,3,2))
                    for alpha in COMMON:
                        for arm in ('sensor','current'):
                            pred=vv+alpha*rr['sensor']
                            if arm=='current':pred=pred+rr['current']-rr['sensor']
                            name=key(arm,mode,op,lam,alpha);specs[name]=dict(kind='residual',arm=arm,op=op,mode=mode,lam=lam,alpha=alpha)
                            allscore[name]=array_score(pred,y,ix,wei)
        sn=min([s for s,p in specs.items() if p.get('arm')!='current'],key=allscore.get);mn=min([s for s,p in specs.items() if p.get('arm')=='current'],key=allscore.get)
        paired=mn.replace('current','sensor');simple='angle/sensor/0'
        names=dict(ordinary=sn,motor=mn,paired=paired,simple=simple,angular_current='angle/current/0')
        use={'prior':{a:ang[h,a] for a in ('sensor','current','stale')}}
        def fit_spec(spec):
            if spec['kind']!='residual':return spec,None
            op,md,lam=spec['op'],spec['mode'],spec['lam'];keep,Y=D[op];v=restrict(vt,md)
            return spec,{a:fit(designmat(v,a)[keep],Y,lam) for a in ('sensor','current','stale')}
        for lbl,ss in names.items():use[lbl]=fit_spec(specs[ss])
        for a in ('stale','swap','zero'):
            info,m=use['motor'];use[a]=({**info,'arm':a},m)
        models[h]=use;scores[h]=allscore;selections[h]=dict(keys=names,oof={lab:allscore[n] for lab,n in names.items()},n_dense_labels={op:len(x[0]) for op,x in D.items()})
    file=OUT/'parameters.pkl';file.write_bytes(pickle.dumps(models,protocol=4))
    write(OUT/'train-selection.json',dict(selection=selections,surface=scores))
    write(OUT/'FROZEN.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),sha=checksum(file),selection=selections,source={n:checksum(OUT/n) for n in ('PROTOCOL.md','model.py','common.py')}))
    print(selections)
class ResidualScorer:
    def __init__(self):
        cfg=read(OUT/'FROZEN.json');assert cfg['sha']==checksum(OUT/'parameters.pkl')
        self.models=pickle.loads((OUT/'parameters.pkl').read_bytes())
    def evaluate(self,p,d,t,T,K):
        f=feats(d,np.array([T]));vis={**f,'x':np.column_stack((f['x'],p['visual'][None]))};result={};B=spatial(p,K)
        for h in (20,50):
            w=f['w'][0]*h*.001;M=self.models[h];prior=M['prior'];rot={}
            for arm in ('sensor','current','stale','swap','zero'):
                model=prior['current' if arm in ('swap','zero') else arm];rot[arm]=w+predict(model,designmat(f,arm))[0]
            for name,(info,ww) in [(k,v) for k,v in M.items() if k!='prior']:
                kind=info['kind'];arm=info.get('arm','sensor');angle=w if kind=='simple' else (rot[arm] if kind=='angle' else rot['sensor'])
                u=base(p,K,angle,h,info['op'])
                if kind=='residual':
                    fv=restrict(vis,info['mode']);s=predict(ww['sensor'],designmat(fv,'sensor'))[0];delta=s*info['alpha']
                    if arm!='sensor':delta+=predict(ww['current' if arm in ('swap','zero') else arm],designmat(fv,arm))[0]-s
                    u=u+B@delta.reshape(3,2)
                result[f'{h}_{name}']=u
        return result
if __name__=='__main__':main()
