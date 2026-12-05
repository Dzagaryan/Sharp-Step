"""Audit reference projection, gate, endpoint and retention directly from images and per-point coordinates."""
import json
from pathlib import Path
import numpy as np
from report_values import HERE,SETS,CONTROLS,STAGES,GROUPS,read,write
def calc(score):
    stem=f"{score['clip']}-{score['first']}"
    methods=('sharp','noisy','candidate',*CONTROLS[:5])
    refs={}
    count=checked_geometry=checked_uv=0
    with np.load(HERE/'images'/(stem+'.npz')) as imgs,np.load(HERE/'traces'/(stem+'.npz')) as tr:
        np.testing.assert_array_equal(imgs['frame_id'],np.arange(score['first'],score['first']+12))
        np.testing.assert_array_equal(tr['frame_id'],imgs['frame_id'])
        assert np.all(imgs['imu_last_s']<=imgs['centers_s']+.0100000001)
        f=imgs['field'].astype('f4')-128
        amplitude=np.sqrt(f[:,0]**2+f[:,1]**2).reshape(len(f),-1)
        magnitudes=np.quantile(amplitude,.75,axis=1);gate=magnitudes>=2.2360680103302
        np.testing.assert_array_equal(gate,tr['strong']);np.testing.assert_array_equal(gate,score['gate'])
        assert int(gate.sum())==score['strong_count']
        inv=imgs['inverse'];sharp=imgs['sharp']
        for name in ('candidate','shuffled'):np.testing.assert_array_equal(imgs[name][~gate],inv[~gate])
        p,r=imgs['pose_origin'],imgs['pose_rotation']
        errs={}
        for basis in ('all','near1'):
            uv=tr[basis+'_truth'];dist=tr[basis+'_depth']
            assert uv.shape==(12,len(dist),2)
            if len(dist):
                focal=276.;center=np.array([191.5,107.5])
                cam=np.column_stack((np.ones(len(dist)),(center-uv[0])/focal))*dist[:,None]
                world=cam@r[0].T+p[0]
                for j in range(len(uv)):
                    local=(world-p[j])@r[j]
                    project=center-focal*local[:,1:]/local[:,:1]
                    np.testing.assert_allclose(project,uv[j],atol=9e-5,rtol=1e-7)
                    checked_geometry+=len(dist)
            masks={'all':np.ones(len(dist),bool),'near4':dist<=4} if basis=='all' else {'near1':np.ones(len(dist),bool),'near1_sharp':tr['near1_sharp_held'][-1]}
            for name in methods:
                pred=tr[basis+'_'+name+'_uv'];fb=tr[basis+'_'+name+'_fb']
                drift=np.linalg.norm(pred.astype('f8')-uv.astype('f8'),axis=2)
                finite=np.isfinite(drift)
                assert np.all(fb[finite[1:]]<=2.)
                assert not np.any(finite[1:] & ~finite[:-1])
                hold=np.logical_and.accumulate(finite & (drift<=1.5),axis=0)
                np.testing.assert_array_equal(hold,tr[basis+'_'+name+'_held'])
                checked_uv+=int(finite.sum())
                for group,mask in masks.items():
                    if not mask.any():
                        assert score['methods'][name][group] is None;continue
                    end=drift[-1,mask]/2;end[~np.isfinite(end)]=2.
                    error=np.where(end<=2,end,2).mean()
                    expected=np.array([error,100*hold[-1,mask].mean()])
                    actual=score['methods'][name][group];assert actual['n']==mask.sum()
                    np.testing.assert_allclose(expected,[actual['epe'],actual['held_pct']],rtol=1e-6,atol=1e-7)
                    refs[group,name]=expected
                    count+=2
        for name in methods:
            if name!='sharp':
                diff=imgs[name].astype('i4')-sharp.astype('i4')
                np.testing.assert_allclose((diff*diff).mean(axis=(1,2,3)),score['methods'][name]['mse'],rtol=1e-12)
                count+=12
    return refs,count,checked_geometry,checked_uv

def main():
    rep=read(HERE/'results.json')
    entries=[];c=geometry=uv_n=0
    for path in sorted((HERE/'scores').glob('*.json')):
        row=read(path)
        if row['status']!='complete':continue
        refs,n,g,u=calc(row);entries.append((row,refs));c+=n;geometry+=g;uv_n+=u
    groups=0
    for stage,limit in STAGES.items():
        for label,filter_gate in GROUPS.items():
            for subset in SETS:
                records=[(row,v) for row,v in entries if limit(row) and filter_gate(row['strong_count']) and (subset,'candidate') in v]
                lookup=rep[stage][label]['sets'][subset]
                routes=sorted({r['clip'] for r,_ in records})
                assert lookup['n_windows']==len(records) and routes==lookup['routes']
                if not routes:continue
                ix=np.random.default_rng(720061).integers(len(routes),size=(20000,len(routes)))
                for control in CONTROLS:
                    diff=np.stack([np.stack([(v[subset,'candidate']-v[subset,control])*[-1,1]
                        for r,v in records if r['clip']==rt]).mean(axis=0) for rt in routes])
                    for i,k in enumerate(['epe','held_pct']):
                        check=lookup['methods'][control][k];np.testing.assert_allclose(diff[:,i].mean(),check['gain'],atol=2e-7)
                        if len(routes)>1:
                            np.testing.assert_allclose(np.quantile(diff[ix,i].mean(axis=1),[.025,.975]),check['interval'],atol=3e-7)
                        groups+=1
    write(HERE/'verification.json',dict(status='passed',windows=len(entries),window_values=c,group_effects=groups,
         geometric_reprojections=geometry,finite_predicted_2d_points=uv_n,all_step_retention_checked=True,
         raw_mse_recomputed=True,all_weak_outputs_byte_exact=True))
if __name__=='__main__':main()
