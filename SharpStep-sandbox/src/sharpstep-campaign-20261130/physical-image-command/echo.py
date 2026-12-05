from prediction import *
def design(d,z):
    end=z['cam_t'][101:700]+.100;t=end-.055;hist=t[:,None]+np.array([-.150,-.075,-.030,0])[None,:]
    u=z['act_command_position'];n=len(t);loc=d['act_state'][:,:48].shape
    age=lambda q:lookup(z['act_t'],u,q,.015)[0].reshape(n,-1)
    j=np.arange(101,700);sh=1.+2*((j*1103515245+349171)%2147483647)/2147483647.
    x=np.column_stack((d['xstate'],d['xvis'],d['old'],d['cmd'],d['act_state']))
    return {'measured':x,'current':np.column_stack((x,age(hist))),'stale':np.column_stack((x,age(hist-.25))),'decoy':np.column_stack((x,age(hist-sh[:,None])))}
def outcome(d,x_train,x_test,method,train):
    targets=make_target(d,'old');k=d['valid']&train&(d['mask'].sum(1)>=8)
    if method=='trees':m=ExtraTreesRegressor(n_estimators=60,min_samples_leaf=12,max_features=.65,n_jobs=1,random_state=827310)
    else:m=make_pipeline(StandardScaler(),Clip(),Ridge(alpha=PARAM[method]*k.sum(),solver='cholesky'))
    m.fit(x_train[k],targets[k]);a=m.predict(x_test).reshape(len(k),8,2)
    return d['xy']+d['base']+np.einsum('tni,tij->tnj',d['basis'],a)
def main():
    bind(0);tag=list(SPEC['train'])[0];d=load(tag,'pre50');idx=np.arange(101,700);train=idx<=370;test=idx>=400
    with np.load(P/'sensors'/(tag+'.npz')) as file:z=dict(file)
    X=design(d,z);method=parse(P/'models/pre50.json')['chosen'];out={};masks=[]
    for arm,a in list(X.items())+[('swap_old',X['stale']),('swap_decoy',X['decoy'])]:
        raw=outcome(d,X['current'] if arm.startswith('swap') else a,a,method,train)
        score,e=errors(d,raw);valid=d['valid']&d['mask'].any(1)&test
        blocks=np.array([score[valid&(idx>=400+i*50)&(idx<450+i*50)].mean() for i in range(6)])
        out[arm]=dict(blocks=blocks.tolist(),mean_px=blocks.mean(),windows=int(valid.sum()),points=int((d['mask']&valid[:,None]).sum()))
    ctrl=np.array(out['measured']['blocks']);rng=np.random.default_rng(81462);draw=rng.integers(6,size=(40000,6))
    for k in out:
        df=ctrl-np.array(out[k]['blocks']);out[k]['gain']=[df.mean(),*np.quantile(df[draw].mean(1),[.025,.975])]
    t=z['act_t'];q=z['act_state_joint_position'];cmd=z['act_command_position'];v=z['act_state_joint_velocity'];c=cmd-q;lag={}
    for ms in (2.5,5,10,20,35,50,75,100):
        j=np.searchsorted(t,t+ms/1000);ok=(t>=40)&(t<70)&(j<len(t));dpos=q[j[ok]]-q[ok]
        a=c[ok].ravel();y=dpos.ravel();vel=(v[ok]*ms/1000).ravel()
        lag[ms]=dict(corr_qerr_displacement=float(np.corrcoef(a,y)[0,1]),corr_gyrovelocity_displacement=float(np.corrcoef(vel,y)[0,1]),msd_rad=float(np.linalg.norm(dpos,axis=1).mean()/np.sqrt(12)))
    write(P/'echo-results.json',dict(method=method,train_denom=int((train&d['valid']).sum()),results=out,joint_lag=lag))
if __name__=='__main__':main()
