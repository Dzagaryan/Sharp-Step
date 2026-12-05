from wheel_model import *
from scorer_vo import read_lidar,evaluate,read,write
def score(T,ts,ref):
    s=evaluate(ts,T,ref,np.ones(len(ts),bool));pick=np.arange(0,len(ts),20)
    a,aa=relative_segments(T,pick);b,bb=relative_segments(ref,pick);err=np.linalg.norm(a-b,axis=1)
    d=np.linalg.norm(b,axis=1)
    s['one_second_chords']=dict(n=len(err),mean_vector_error_m=float(err.mean()),median_vector_error_m=float(np.median(err)),reference_sum_m=float(d.sum()),estimate_sum_m=float(np.linalg.norm(a,axis=1).sum()),relative_vector_error_pct=float(100*err.sum()/d.sum()))
    return s,err
def run():
    dir0=D.parent;dev=np.load(dir0/'dev-gyro/short-2-30-raw-20-0.2-1.npz')
    t=dev['ts'];rr=read_lidar(t);ch=channels(t);cfg=fit(ch,rr,t);w,slip,stop=predict(ch,cfg,'wheel_gyro')
    opt=[0.,.25,.5,.75,1.];cost=[]
    for beta in opt:
        T=fuse(dev['T'],dev['reason']=='ok',w,beta,slip);cost.append(score(T,t,rr)[1].mean())
    cfg['vision_weight']=opt[int(np.argmin(cost))];cfg['fusion_train_mean_1s_m']=list(cost);cfg['train_chords']=len(t[::20])-1
    write(D/'coefficients.json',cfg)
    # From here all parameters are frozen; the HDF5 reference below is read only after operational output was formed.
    test={k:np.load(dir0/'test'/f'short-31-111-{k}-20-0.2-1.npz') for k in ('raw','first_blind')};ts=test['raw']['ts']
    data=channels(ts);paths={}
    for m in ['constant_gyro','wheel_only','wheel_gyro_raw','wheel_gyro']:
        paths[m],slip,stop=predict(data,cfg,m)
    for k,z in test.items():
        paths[k+'_visual_gyro']=z['T'];v=z['reason']=='ok';paths[k+'_fused']=fuse(z['T'],v,paths['wheel_gyro'],cfg['vision_weight'],slip)
        paths[k+'_fused_no_disagreement_gate']=fuse(z['T'],v,paths['wheel_gyro'],cfg['vision_weight'],np.zeros(len(slip),bool))
    np.savez(D/'output-paths.npz',ts=ts,disagree=slip,low_speed=stop,**paths)
    ref=read_lidar(ts);metrics={};groups={};ix=np.arange(0,len(ts),20)
    aggregate=lambda a:np.array([np.mean(a[left+1:right+1]) for left,right in zip(ix,ix[1:])])
    rf,_=relative_segments(ref,ix);dist=np.linalg.norm(rf,axis=1)
    g={'disagreement':aggregate(slip)>=.20,'calm':aggregate(slip)<.20,'low_motion_0.1m':dist<.1,'moving_at_least_0.1m':dist>=.1,'low_speed_encoder':aggregate(stop)>=.5}
    for k,T in paths.items():
        full,err=score(T,ts,ref);metrics[k]=full;groups[k]={n:dict(n=int(v.sum()),mean_error_m=float(err[v].mean()) if v.any() else None) for n,v in g.items()}
    fd=np.diff(data['comparison_qdq'],axis=0)/np.diff(data['measured_times'])[:,None];rate=data['measured_dq'][1:]
    audit=dict(hz=float(1/np.median(np.diff(data['measured_times']))),q_difference_dq_correlation=[float(np.corrcoef(fd[:,j],rate[:,j])[0,1]) for j in range(4)],
       motor_rows=len(data['measured_times']),median_abs_wheel_speed_rad_s=np.median(abs(data['measured_dq']),axis=0).tolist(),at_frames_dq_age_ms_p50_p95_max=(1000*np.quantile(data['age'][data['at']],[.5,.95,1])).tolist(),
       n_disagree_intervals=int(slip.sum()),n_low_speed_intervals=int(stop.sum()),n_intervals=len(ts)-1)
    write(D/'results.json',dict(parameters=cfg,metrics=metrics,regimes=groups,source_audit=audit))
if __name__=='__main__':run()
