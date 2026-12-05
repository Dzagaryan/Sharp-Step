from scorer_vo import *
from pathlib import Path
import collections
def angular(ts,rot,ref):
    diff=Rotation.from_matrix(rot.transpose(0,2,1)@ref).magnitude()*180/np.pi
    table={}
    for sec in (.1,1.,5.,10.):
        st=np.arange(ts[0],ts[-1]-sec+.001,sec)
        a=old.nearest(ts,st);b=old.nearest(ts,st+sec)
        x=rot[a].transpose(0,2,1)@rot[b];y=ref[a].transpose(0,2,1)@ref[b]
        err=np.rad2deg(Rotation.from_matrix(x.transpose(0,2,1)@y).magnitude())
        table[str(sec)]=dict(n=len(err),mean_deg=float(np.mean(err)),p95_deg=float(np.percentile(err,95)),values_deg=err.tolist())
    return dict(terminal_deg=float(diff[-1]),mean_orientation_deg=float(np.mean(diff)),rpe=table)
def record(q):
    valid=q['reason']=='ok';valid[0]=True
    return dict(n=len(valid),valid_steps=int(valid[1:].sum()),failed_steps=int((~valid[1:]).sum()),coverage=float(valid[1:].mean()),
          reasons=dict(collections.Counter(q['reason'].tolist())),stereo_updates=int(np.sum(q['added']>0)),mean_inliers=float(np.mean(q['inliers'][1:])),
          vo_ms_med=float(np.median(q['time_ms'])),vo_ms_p95=float(np.percentile(q['time_ms'],95)),sync_max_abs_ms=float(np.max(abs(q['offset_ms']))))
def main():
    devs={}
    for p in (D/'dev').glob('*.npz'):
        with np.load(p) as q:
            ts=q['ts'];r=read_lidar(ts);devs[p.stem]=evaluate(ts,q['T'],r,q['reason']=='ok')
    train=devs['short-2-30-raw-20-0.2-0'];scale=train['reference_distance_m']/train['reported_distance_m']
    paths=sorted((D/'test').glob('*.npz'));assert len(paths)==10,len(paths)
    sets={};extras={};by10={};bounds={}
    for file in paths:
        ride,stage,end,method,hz,rate,g=file.stem.split('-');key=method+('+gyro' if g=='1' else '')
        with np.load(file) as q:
            ts=q['ts'];tr=q['T'];v=q['reason']=='ok';meta=record(q)
            if ride=='short':
                r=read_lidar(ts);hf=read_lidar(ts,'hf_odom');s=evaluate(ts,tr,r,v);meta.update(s)
                t0=dict(hf=evaluate(ts,tr,hf,v),lagminus5=evaluate(ts,tr,read_lidar(ts,lag=-.005),v),lagplus5=evaluate(ts,tr,read_lidar(ts,lag=.005),v))
                if key=='raw':t0['high_low_reference']=evaluate(ts,hf,r,np.ones(len(v),'?'))
                sc=tr.copy();sc[:,:3,3]*=scale;t0['train_scale']=evaluate(ts,sc,r,v)
                bytes=[]
                for i in range(8):
                    left=int(old.nearest(ts,ts[0]+i*10));right=int(old.nearest(ts,ts[0]+(i+1)*10));ss=slice(left,right+1)
                    segment=evaluate(ts[ss],np.linalg.inv(tr[left])@tr[ss],np.linalg.inv(r[left])@r[ss],v[ss])
                    bytes.append(dict(segment=i,terminal_m=segment['terminal_m'],terminal_deg=segment['terminal_deg'],ate_segment_rmse_m=segment['ate_rmse_m'],rpe1_m=segment['rpe']['1.0']['translation_m'],dist_m=segment['reference_distance_m']))
                by10[key]=bytes;extras[key]=t0
            else:
                r=gyro_traj(ride,ts,False);meta.update(angular(ts,tr[:,:3,:3],r));meta['reported_distance_m']=float(np.linalg.norm(np.diff(tr[:,:3,3],axis=0),axis=1).sum())
                for pr,lag in [('gyro_minus5',-.005),('gyro_plus5',.005)]:
                    a=angular(ts,tr[:,:3,:3],gyro_traj(ride,ts+lag,False));meta[pr]=[a['terminal_deg'],a['rpe']['1.0']['mean_deg']]
                if key=='raw':
                    invr=r.transpose(0,2,1);a=angular(ts,tr[:,:3,:3],invr);bounds['long_wrong_direction']=[a['terminal_deg'],a['rpe']['1.0']['mean_deg']]
            sets.setdefault(ride,{})[key]=meta
        if key=='raw':
            z=np.repeat(np.eye(4)[None],len(ts),0)
            bounds[ride+'_no_motion']=evaluate(ts,z,read_lidar(ts),np.zeros(len(ts),'?')) if ride=='short' else angular(ts,z[:,:3,:3],r)
    comp={}
    for k in ('photon','clahe','first_blind','raw+gyro','first_blind+gyro'):
        b='raw+gyro' if k=='first_blind+gyro' else 'raw';a=sets['short'][k];control=sets['short'][b]
        seg={}
        for metric in ('terminal_m','terminal_deg','ate_segment_rmse_m','rpe1_m'):
            vals=np.array([v[metric]-w[metric] for v,w in zip(by10[b],by10[k])]);seg[metric]=dict(mean_reduction=float(vals.mean()),benefit_blocks=int(np.sum(vals>0)),n=len(vals),values=vals.tolist())
        comp[k+' vs '+b]=dict(terminal_m_reduction=control['terminal_m']-a['terminal_m'],ate_rmse_reduction=control['ate_rmse_m']-a['ate_rmse_m'],terminal_deg_reduction=control['terminal_deg']-a['terminal_deg'],relative_segments=seg)
    write(D/'results.json',dict(development=devs,train_raw_fixed_scale=scale,short=sets['short'],long=sets['long'],reference_sensitivity=extras,comparisons=comp,short_disjoint_segments=by10,baselines=bounds))
if __name__=='__main__':main()
