"""Recompute endpoint, retention, initial proposal, point coverage and packet cutoffs without the tracker code."""
from pathlib import Path
import json
import numpy as np
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def verify(folder,label):
    cases=sorted((folder/'scores'/label).glob('*.json'))
    checks=points=windows=0
    for f in cases:
        row=read(f);key=row['key']
        with np.load(folder/'traces'/label/(key+'.npz')) as z:
            for w in row['windows']:
                windows+=1;p=f"{w['start']}_{w['schedule']}";truth=z[p+'_truth'];na=w['all'];jump=4 if w['schedule']=='gap' else 8
                for arm,d in w['methods'].items():
                    xy=z[p+'_'+arm+'_uv'];pred=z[p+'_'+arm+'_guess']
                    diff=np.sqrt(np.square(xy.astype('f8')-truth).sum(axis=2))/2.
                    init=np.sqrt(np.square(pred.astype('f8')-truth).sum(axis=2))/2.
                    valid=np.isfinite(diff)
                    assert not np.any(valid[1:]&~valid[:-1])
                    np.testing.assert_array_equal(xy[0],truth[0])
                    ret=np.all(valid & (diff<=.75),axis=0)
                    cap=np.clip(np.where(valid,diff,2),0,2)
                    for sub,ii in [('all',np.arange(na)),('near1',np.arange(na,xy.shape[1]))]:
                        if not len(ii):assert d[sub] is None;continue
                        correct=np.array([cap[-1,ii].mean(),ret[ii].mean()*100,cap[jump,ii].mean(),valid[jump,ii].mean()*100])
                        np.testing.assert_allclose(correct,[d[sub][k] for k in ('epe','ret','jump_epe','jump_flow')],atol=2e-6,rtol=1e-7)
                        assert d[sub]['n']==len(ii)
                        subset=init[jump,ii]
                        if np.isfinite(subset).any():np.testing.assert_allclose(d[sub]['jump_pred'],np.nanmean(subset),rtol=4e-7,atol=2e-6)
                        checks+=6
                    log=z[p+'_'+arm+'_cut']
                    if len(log):
                        assert log.shape==(len(xy)-1,3)
                        assert np.all(log[:,2]<=log[:,0]+1e-10)
                        checks+=len(log)
                    points+=int(valid.sum())
    return dict(cases=len(cases),window_schedules=windows,checked_values=checks,observed_xy=points)
def source_audit():
    from run import CORP,poses,sensors
    from tracking import rotation
    import scipy.spatial.transform
    f=CORP/'motion/44.npz'
    with np.load(f) as z:
        sens=sensors(z);c=z['reference_s'];pairs=[(c[38],c[39]),(c[41],c[46]),(c[101],c[106])]
        out=[]
        for a,b in pairs:
            _,mat=poses(z,np.array([a,b]));true=mat[0].T@mat[1]
            for early in (False,True):
                R,cut,_,_=rotation(sens,a,b,early,None,'gyro')
                copy=sens[2].copy();copy[sens[1]>cut+1e-10]=1234.
                compare=rotation((sens[0],sens[1],copy),a,b,early,None,'gyro')[0]
                np.testing.assert_array_equal(R,compare)
                deg=lambda rot:float(scipy.spatial.transform.Rotation.from_matrix(rot).magnitude()*180/np.pi)
                out.append(dict(early=early,interval_ms=(b-a)*1000,gt_rotation_deg=deg(true),error_deg=deg(R.T@true)))
                # Packet before receipt behaves as if no preview existed; direction cannot influence output.
                rq=rotation(sens,a,b,True,(b+.1,a,b,.8),'early_plan')[0]
                rq0=rotation(sens,a,b,True,None,'early_gyro')[0];np.testing.assert_array_equal(rq,rq0)
    return out
if __name__=='__main__':
    from summarize import write
    allr={}
    for label in ('train','validation','transfer','fork'):allr[label]=verify(H,label)
    allr['confirmation']=verify(H/'confirm','confirmation')
    for label in ('train','validation','transfer'):allr['extra_'+label]=verify(H/'extra',label)
    assert allr['confirmation']['cases']==30
    allr['future_poison_and_sign']=source_audit()
    write(H/'verification.json',allr)
