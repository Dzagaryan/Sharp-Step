from scorer_vo import *
def main():
    with h5py.File(old.CACHE/'short/data.h5') as f:
        grp=f['robot/sport'];t=grp['t'][:];p=grp['position'][:];v=grp['velocity'][:];yaw=grp['yaw_speed'][:];modes,counts=np.unique(grp['mode'][:],return_counts=True)
        detail={k:dict(shape=list(o.shape),n_nonzero=int(np.count_nonzero(o[:]))) for k,o in grp.items() if k!='t'}
    assert np.all(np.diff(t)>0) and not np.any(p) and not np.any(v) and not np.any(yaw)
    with np.load(D/'test/short-31-111-raw-20-0.2-1.npz') as z:
        T=z['T'];ts=z['ts'];ok=z['reason']=='ok'
    ix=np.searchsorted(t,ts,side='right')-1;assert ix.min()>=0 and np.max(t[ix]-ts)<=0
    age=ts-t[ix];ref=read_lidar(ts);rg=gyro_traj('short',ts,True)
    base=np.repeat(np.eye(4)[None],len(ts),0);base[:,:3,3]=p[ix]-p[ix[0]]
    def mixed(alpha):
        o=T.copy();o[0,:3,3]=0
        for i in range(1,len(ts)):
            a=alpha if ok[i] else 0.
            delta=T[i,:3,3]-T[i-1,:3,3]
            # Rotation into any world frame preserves this actually recorded zero velocity.
            vel=v[ix[i-1]];o[i,:3,3]=o[i-1,:3,3]+a*delta+(1-a)*vel*(ts[i]-ts[i-1])
        return o
    ff=mixed(1.);assert np.max(abs(ff-T))<1e-10
    pos=evaluate(ts,base,ref,np.ones(len(ts),bool))
    raw_vendor={k:pos[k] for k in ('n','duration','reference_distance_m','reported_distance_m','terminal_m','ate_rmse_m','end_pct')}
    base[:,:3,:3]=rg
    cfg=dict(archived_msgs=len(t),source_start_stop_s=[float(t[0]),float(t[-1])],mode_counts=dict(zip(map(str,modes),map(int,counts))),fields=detail,
      heldout_messages=int(len(np.unique(ix))),heldout_age_ms_p50_p95_max=(1000*np.quantile(age,[.5,.95,1])).tolist(),vendor_position_only=raw_vendor,
      position_plus_gyro=evaluate(ts,base,ref,np.ones(len(ts),bool)),visual_gyro=evaluate(ts,T,ref,ok),vendor_fallback=evaluate(ts,ff,ref,ok),equal_fusion=evaluate(ts,mixed(.5),ref,ok),
      fallback_identical_max_abs=float(np.max(abs(ff-T))),max_true_motion_during_vendor_zero_m=float(np.max(np.linalg.norm(ref[:,:3,3],axis=1))))
    write(D/'vendor.json',cfg)
if __name__=='__main__':main()
