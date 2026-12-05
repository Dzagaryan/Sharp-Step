from prediction import *
def condition(d):
    return {'all':d['valid'],'command_available':d['valid']&d['hascmd'],'changed':d['valid']&d['change'],'fresh_after_last':d['valid']&d['after'],'changed_after_last':d['valid']&d['change']&d['after'],'no_recent_command':d['valid']&~d['hascmd']}
def outputs(d,model):
    pred={'last':d['xy'],'flow':d['xy']+d['cv'],'gyro':d['xy']+d['gyro'],'physics_vision':d['xy']+d['base']}
    for arm in ALLARMS:
        a=est(d,arm,model[arm])
        if arm in ('current','lagged','decoy','metadata'):a[~d['hascmd']]=pred['old'][~d['hascmd']]
        pred[arm]=a
    for aux,k in [('swap_old','old'),('swap_decoy','shuf')]:
        a=est(d,'current',model['current'],k);a[~d['hascmd']]=pred['old'][~d['hascmd']];pred[aux]=a
    return pred
def late_track(d,outs,idxs):
    f=np.load(P/'working-rgb'/(d['tag']+'.npy'),mmap_mode='r')
    cfg=dict(winSize=(15,15),maxLevel=2,criteria=(3,14,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=1e-4)
    for name in idxs:
        guess=outs[name];refined=np.zeros_like(d['xy']);ok=np.zeros(d['mask'].shape,bool)
        for t in range(len(guess)):
            s=d['has'][t];p=d['xy'][t,s,None].astype('f4');q0=guess[t,s,None].astype('f4')
            if not len(p):continue
            q,st,_=cv2.calcOpticalFlowPyrLK(f[t+1],f[t+2],p,q0.copy(),**cfg);q=q[:,0];st=st[:,0].astype(bool)
            st&=np.isfinite(q).all(1)&(q[:,0]>=0)&(q[:,0]<480)&(q[:,1]>=0)&(q[:,1]<320)
            refined[t,s]=q;ok[t,s]=st
        yield 'late_rgb_'+name,refined,ok
def evaluate(d,model,late):
    pred=outputs(d,model);rows={};raw={}
    out=P/'traces'/d['mode']/(d['tag']+'.npz');out.parent.mkdir(exist_ok=True,parents=True)
    raw.update(id=np.arange(101,700),xy=d['xy'],target=d['target'],mask=d['mask'],source_exists=d['has'],**{'group_'+k:v for k,v in condition(d).items()})
    def add(name,pred,success):
        e=np.linalg.norm(pred-d['target'],axis=2);v=d['mask'];e=np.where(success,e,20.);n=v.sum(1);score=(np.minimum(e,20)*v).sum(1)/n.clip(1);raw['score_'+name]=score.astype('f4')
        if name in ('current','old','body','metadata','swap_decoy','late_rgb_current','late_rgb_old','late_rgb_last','late_rgb_gyro','isolated_state','flow','physics_vision','gyro'):
            raw['xy_'+name]=pred.astype('f4');raw['success_'+name]=success
        by={}
        for k,m in condition(d).items():
            m=m&(n>0);valid=m[:,None]&v;vals=e[valid];good=e[valid&success]
            by[k]=dict(windows=int(m.sum()),points=int(valid.sum()),EPE_cap20=float(np.mean(score[m])) if m.any() else None,
                       pooled_cap20=float(np.minimum(vals,20).mean()) if len(vals) else None,
                       median_p90_p99=np.quantile(vals,[.5,.9,.99]).tolist() if len(vals) else None,
                       miss2=float((vals>2).mean()) if len(vals) else None,late_failed=int((valid&~success).sum()))
        rows[name]=by
    for arm,p in pred.items():add(arm,p,np.ones(d['mask'].shape,bool))
    if late:
        for arm,p,s in late_track(d,pred,['last','gyro','flow','old','current']):add(arm,p,s)
    np.savez_compressed(out,**raw)
    return dict(methods=rows,source=int(d['has'].sum()),fb=int(d['fb'].sum()),ncc=int(d['ncc'].sum()),verified=int(d['mask'].sum()),past=int(d['past'].sum()),all_windows=len(d['valid']),eligible=int(d['valid'].sum()),valid_without_labels=int((d['valid']&~d['mask'].any(1)).sum()),window_populations={k:int(m.sum()) for k,m in condition(d).items()},eligible_command_age_ms=quant(d['age'][d['valid']&d['hascmd']]*1000))
def lane(tag):
    bind(ordered.index(tag));assert (P/'FROZEN.json').exists()
    for mode in ('pre50','pre25','delay20','late_imu'):
        ds=load(tag,mode);ds['mode']=mode
        model=pickle.loads((P/'models'/(mode+'.pkl')).read_bytes());r=evaluate(ds,model,mode in ('pre50','late_imu'))
        write(P/'score'/mode/(tag+'.json'),r)
    with np.load(P/'inputs'/'pre75'/(tag+'.npz')) as z:
        write(P/'score'/'pre75'/(tag+'.json'),dict(camera_complete=int(z['coverage'].sum()),eligible=int(z['valid'].sum())))
if __name__=='__main__':
    while not (P/'FROZEN.json').exists():time.sleep(.4)
    with ProcessPoolExecutor(4) as q:list(q.map(lane,list(SPEC['holdout'])))
