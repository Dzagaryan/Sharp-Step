from experiment import *
from collections import defaultdict
def ints(a,counts=None):
    a=np.asarray(a,'f8')
    counts=np.ones_like(a) if counts is None else np.asarray(counts,float)
    n=len(a)
    idx=np.random.default_rng(41362).integers(n,size=(40000,n))
    weighted=a*counts
    m=weighted[idx].sum(1)/counts[idx].sum(1)
    loo=(weighted.sum()-weighted)/(counts.sum()-counts)
    return dict(mean=float(weighted.sum()/counts.sum()),ci95=np.quantile(m,[.025,.975]).tolist(),n_blocks=n,wins=int((a>0).sum()),equal_block_mean=float(a.mean()),range_loo=[float(loo.min()),float(loo.max())])
def main():
    d,K=source_data();ws=windows('test');spec=read(H/'FROZEN.json');res={};traces={}
    changed=np.r_[False,np.any(np.diff(d['cmd'],axis=0)!=0,1)];tcmd=d['ct'][changed]
    for h in HORIZ:
        rows=[];co=spec['selection'][str(h)]['coeff']
        for w in ws:
            j=w['j'];p=dict(np.load(H/'observations/test'/f'{j}.npz'));z=dict(np.load(H/'traces'/str(h)/f'{j}.npz'));ids=z['verified'];obs=z['observed']
            preds={s[5:]:v for s,v in z.items() if s.startswith('pred_')};preds['full_gyro']=optic(p,K,z['true_angle'],h,*co)
            for s,v in preds.items():assert v.shape==p['uv'].shape and np.isfinite(v).all()
            errors={s:err(a[ids],obs) for s,a in preds.items()}
            am={s[6:]:np.rad2deg((R.from_rotvec(z['true_angle']).inv()*R.from_rotvec(v)).magnitude()) for s,v in z.items() if s.startswith('angle_')}
            stats={s:[float(v.mean()),float(np.quantile(v,.95)),float(100*np.mean(v<=1))] for s,v in errors.items()} if len(ids) else {}
            pt=z['times'];ca=w['clock']-.0025;elapsed=1000*(ca-tcmd[np.searchsorted(tcmd,ca,'right')-1])
            rows.append(dict(j=j,block=w['block'],n_assigned=len(z['uv']),visible=len(ids),cycles=int(z['ncycle']),poseok=bool(z['poseok']),clock=pt.tolist(),angles=am,point_stats=stats,age=1000*z['ages'],change_age_ms=elapsed,
                actual_minus_requested_ms=1000*(pt[4]-pt[3]),actual_future_ms=1000*(pt[4]-pt[1]),last_source_to_decision_ms=1000*(pt[1]-pt[2]),n_donor=int(z['n_donor']),geom_check=err(z['geometry'],obs),motion=err(p['uv'][ids],obs),cmd_moved=err(preds['angular_current'][ids],preds['angular_sensor'][ids])))
        b=np.array([r['block'] for r in rows]);vb=np.array([r['visible']>0 for r in rows]);blocks=np.unique(b)
        names=next(r['point_stats'].keys() for r in rows if r['visible'])
        units=['mean_epe','mean_p95','fraction_in_1_percent'];alg={};blk={}
        for m in names:
            vals=np.array([r['point_stats'][m] for r in rows if r['visible']]);blk[m]=np.stack([vals[b[vb]==i].mean(0) for i in blocks])
            alg[m]=dict(zip(units,vals.mean(0).tolist()))
        pairs=[('angular_sensor','angular_current'),('angular_stale','angular_current'),('angular_swap','angular_current'),('angular_zero','angular_current'),('pixel_sensor','pixel_current'),('pixel_stale','pixel_current'),('pixel_swap','pixel_current'),('pixel_zero','pixel_current'),('angular_held','angular_sensor'),('angular_held','angular_current'),('angular_sensor','angular_late'),('angular_sensor','full_gyro'),('angular_held','angular_late'),('angular_late','full_gyro'),('individual','angular_current'),('rigid','angular_current'),('mix','angular_current'),('hold','angular_current'),('angular_sensor','pixel_sensor'),('angular_current','pixel_current')]
        en={}
        for a,c in pairs:
            diff=blk[a]-blk[c];en[a+' minus '+c]={k:ints(v if i!=2 else -v, np.bincount(b[vb],minlength=len(blocks))) for i,(k,v) in enumerate(zip(units,diff.T))}
        angles={m:np.array([np.mean([r['angles'][m] for r in rows if r['block']==i]) for i in blocks]) for m in rows[0]['angles']};phys={a+' minus '+c:ints(angles[a]-angles[c],np.bincount(b,minlength=len(blocks))) for a,c in [('held','sensor'),('held','current'),('sensor','current'),('stale','current'),('swap','current'),('sensor','late')]}
        by={int(i):dict(n=int((b==i).sum()),visible_w=int(((b==i)&vb).sum()),visible_points=sum(r['visible'] for r in rows if r['block']==i),angular_sensor_epe=blk['angular_sensor'][i,0],angular_current_epe=blk['angular_current'][i,0],direct_sensor_epe=blk['pixel_sensor'][i,0],direct_current_epe=blk['pixel_current'][i,0]) for i in blocks}
        res[h]=dict(n_windows=len(rows),with_reference=int(vb.sum()),reference_pnp_windows=sum(r['poseok'] for r in rows),n_assigned=sum(r['n_assigned'] for r in rows),n_stereo_cycles=sum(r['cycles'] for r in rows),n_verified=sum(r['visible'] for r in rows),
             geometry_verified_p50_p95=np.quantile(np.concatenate([r['geom_check'] for r in rows]),[.5,.95]).tolist(),measured_pixel_motion_p50_p95=np.quantile(np.concatenate([r['motion'] for r in rows]),[.5,.95]).tolist(),
             changed_prediction_p50_p95=np.quantile(np.concatenate([r['cmd_moved'] for r in rows]),[.5,.95]).tolist(),future_horizon_ms=np.quantile([r['actual_future_ms'] for r in rows],[0,.5,1]).tolist(),
             time_discrepancy_ms=np.quantile([r['actual_minus_requested_ms'] for r in rows],[0,.5,1]).tolist(),sensor_last_age_ms=np.quantile([r['last_source_to_decision_ms'] for r in rows],[0,.5,1]).tolist(),last_new_motor_value_age_ms=np.quantile([r['change_age_ms'] for r in rows],[.1,.5,.9]).tolist(),motor_updated_last_20ms=int(sum(r['change_age_ms']<=20 for r in rows)),channels_p50_age_ms=np.median([r['age'] for r in rows],axis=0).tolist(),absolute=alg,effect=en,angular_deg_absolute={k:float(np.average(v,weights=np.bincount(b))) for k,v in angles.items()},angular_deg_effect=phys,by_block=by)
        print(h,'coverage',res[h]['n_verified'],res[h]['n_assigned'],'optim',en['angular_sensor minus angular_current']['mean_epe'],'direct',en['pixel_sensor minus pixel_current']['mean_epe'],flush=True)
    write(H/'results.json',res)
if __name__=='__main__':main()
