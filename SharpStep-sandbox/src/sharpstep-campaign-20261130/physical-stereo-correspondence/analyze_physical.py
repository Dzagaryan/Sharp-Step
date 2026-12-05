"""All prospectively assigned physical windows including failures. Cluster inference by time block."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from source import HERE,read,write
CAND='grid/chain';CAP=np.array([15.,250.]);Q=[0,.1,.5,.9,1]
def q(a):return np.quantile(a,Q).tolist() if len(a) else None
def difference(x,y):return float(np.rad2deg((R.from_rotvec(x).inv()*R.from_rotvec(y)).magnitude()))
def stats(x):return dict(n=len(x),mean=float(np.mean(x)),q=q(x)) if len(x) else dict(n=0)
def calibration():
    from source import CACHE,data,h5py,rig
    result={}
    with h5py.File(CACHE/'short/data.h5') as h:
        left=h['calib/imgl_T_imu'][:];right=h['calib/imgr_T_imu'][:] if 'calib/imgr_T_imu' in h else None
        for name in ['short','long']:
            z=data(name);cal=rig(z);rel=z['right_to_left'];v={'rotation_determinant':float(np.linalg.det(rel[:3,:3])),'rectification_determinant':float(np.linalg.det(cal['r1']))}
            if right is not None:v['stereo_vs_composed_IMU_matrix_max_abs']=float(abs(rel-left@np.linalg.inv(right)).max())
            result[name]=v
    return result

def evaluate_spec(w,ref,bank):
    truth=np.asarray(ref['center'])*1000 if ref['center'] is not None else None;gr=bank['causal_backup']['orient'];out={}
    def values(part):
        active=part['ok'];a=part['orientation'] if active else gr;t=1000*np.array(part['translation'] if active else [0,0,0]);ang=difference(ref['orient'],a)
        mm=np.linalg.norm(t-truth) if truth is not None else 0.;pred=np.linalg.norm(t);true=np.linalg.norm(truth) if truth is not None else 0.
        directional=None
        if active and true>=20 and pred>.0001:directional=float(np.rad2deg(np.arccos((truth@t/(true*pred)).clip(-1,1))))
        return dict(valid=active, cap=np.minimum(CAP,[ang,mm]).tolist() if active else CAP.tolist(),fallback=[ang,mm],length=pred,bias=pred-true,length_error=abs(pred-true),truth=true,dir=directional)
    for method,det in w['methods'].items():
        for policy,est in det['est'].items():
            # Original native joint-map priority is merge, direct, then two-segment pose. Older workers can omit final rescue.
            if policy=='merge' and not est['ok'] and det['est']['chain']['ok']:est=det['est']['chain']
            out[method+'/'+policy]=values(est)
    out['gyrozero']=values(dict(ok=True,orientation=gr,translation=[0,0,0]));return out

def summarize(group,refs,override=None,simple=False):
    kk=override or ('lidar100' if group[0][0]=='short' else 'gyro')
    banks=[refs[ride+'/'+w['id']] for ride,w,records in group];values=[evaluate_spec(records,bank[kk],bank) for (_,_,records),bank in zip(group,banks)]
    blocks=np.array([w['block'] for _,w,_ in group]);classes=np.unique(blocks);n=len(classes);N=len(values)
    rng=np.random.default_rng(11838);wt=rng.multinomial(n,[1/n]*n,20000)/n
    def agg(a):return np.stack([np.mean(np.asarray(a)[blocks==b],axis=0) for b in classes])
    arr={};table={}
    positional=banks[0][kk]['center'] is not None;columns=[0,1,2] if positional else [0,2]
    ref_motion=[np.linalg.norm(np.asarray(b[kk]['center']))*1000 for b in banks] if positional else []
    for key in values[0]:
        obs=[v[key] for v in values];valid=np.array([o['valid'] for o in obs]);mm=np.array([o['fallback'] for o in obs]);p=np.array([o['cap']+[float(o['valid'])] for o in obs]);t=agg(p);arr[key]=t
        t0=t.mean(0);tab=dict(valid=int(valid.sum()),n=N,blocked_mean=t0[columns].tolist(),windowmean=p.mean(0)[columns].tolist(),block_values=t[:,columns].tolist(),
           conditional_errors=mm[valid,:2 if positional else 1].mean(0).tolist() if valid.any() else None,gyrozero_fallback=agg(mm)[:,:2 if positional else 1].mean(0).tolist(),
           predicted_length_mm=stats([o['length'] for o in obs if o['valid']]))
        if positional:
            tab.update(length_error_mm=stats([o['length_error'] for o in obs if o['valid']]),signed_length_bias_mm=stats([o['bias'] for o in obs if o['valid']]),
                conditional_vector_error_pct=(100*mm[valid,1].sum()/np.sum(np.array(ref_motion)[valid])) if valid.any() else None,
                gyrozero_vector_error_pct=100*mm[:,1].sum()/np.sum(ref_motion),direction_error_if_20mm_deg=stats([o['dir'] for o in obs if o['dir'] is not None]))
        table[key]=tab
    groups={'orb':['orb/'+p for p in ('direct','chain','merge','rescue')],
            'strong_global':[s+'/'+p for s in ('global_all','global_pure') for p in ('direct','chain','merge','rescue')],
            'equal_policy_global':[s+'/chain' for s in ('global_all','global_pure')],
            'tile_unconstrained':['tile_pure/chain','tile_all/chain'], 'gyrozero':['gyrozero']}
    paired={}
    for g,competitors in groups.items():
        result=[]
        for j in columns:
            delta=np.stack([(arr[k][:,j]-arr[CAND][:,j])*(1 if j<2 else -1) for k in competitors],axis=1);mean=delta.mean(0);i=np.argmin(mean);k=competitors[i]
            ok=[v[k]['valid'] and v[CAND]['valid'] for v in values];common=np.mean([v[k]['fallback'][j]-v[CAND]['fallback'][j] for v,take in zip(values,ok) if take]) if j<2 and any(ok) else None
            result.append(dict(control=k,gain=mean[i],ci=np.quantile((wt@delta).min(1),[.025,.975]).tolist() if n>1 else None,common_valid_n=sum(ok),common_valid_gain=common,
                         wins_losses_ties=[int((delta[:,i]>1e-9).sum()),int((delta[:,i]<-1e-9).sum()),int((abs(delta[:,i])<=1e-9).sum())]))
        paired[g]=result
    if simple:return {k:paired[k] for k in ['strong_global','orb']}
    features={}
    for name in group[0][2]['methods']:
        methods=[d['methods'][name] for _,_,d in group];closure=[d['stage']['closure'] for d in methods if d['stage']['closure']['ok']];chosen=[d['est']['chain'] for d in methods];origin=[d['est']['direct'] for d in methods]
        features[name]=dict(initial=stats([d['initial'] for d in methods]),cells=stats([d['occupied_initial'] for d in methods]),median_depth_m=stats([d['median_depth_m'] for d in methods if d['median_depth_m'] is not None]),endtracks=stats([d['end_tracks'] for d in methods]),
           inliers=stats([d['inliers'] for d in origin]),inliercells=stats([d['occupancy'] for d in origin]),valid_joint=sum(d['ok'] and d['selected']=='first_choice' for d in chosen),
           closure_rot_deg=stats([np.rad2deg(np.linalg.norm(d['orientation'])) for d in closure]),closure_trans_mm=stats([1000*np.linalg.norm(d['translation']) for d in closure]))
    reference={}
    for k in banks[0]:
        angular=[difference(b[kk]['orient'],b[k]['orient']) for b in banks];trans=[1000*np.linalg.norm(np.subtract(b[kk]['center'],b[k]['center'])) for b in banks if b[kk]['center'] is not None and b[k]['center'] is not None]
        reference[k]=dict(angular_deg=stats(angular),translation_mm=stats(trans))
    return dict(n=N,blocks=np.bincount(blocks,minlength=8).tolist(),ref=kk,ref_motion_mm=stats(ref_motion),ref_rotation_deg=stats([np.rad2deg(np.linalg.norm(b[kk]['orient'])) for b in banks]),
        true_unseen_n=sum(w['outside_prior_photometric'] for _,w,_ in group),max_stereo_skew_ms=max(w['max_sync_ms'] for _,w,_ in group),
        reference_sensitivity=reference,table=table,paired=paired,detector=features)

def main():
    specs=read(HERE/'design.json');refs=read(HERE/'references.json');groups={}
    for r in specs:
        for w in specs[r]['windows']:
            k=r+str(w['hz']);groups.setdefault(k,[]).append((r,w,read(HERE/'records'/r/(w['id']+'.json'))))
    full={k:summarize(g,refs) for k,g in groups.items()};alt={}
    for k,g in groups.items():
        options=('lidar10','lidar-5','lidar5','mount2axis0','mount2axis1','mount2axis2','gyro') if k.startswith('short') else ('gyro-5','gyro5')
        alt[k]={o:summarize(g,refs,o,True) for o in options}
    write(HERE/'results.json',full);write(HERE/'sensitivity.json',alt);write(HERE/'calibration-check.json',calibration())
if __name__=='__main__':main()
