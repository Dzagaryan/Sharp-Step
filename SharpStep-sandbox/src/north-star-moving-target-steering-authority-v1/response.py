"""Сверка реального запаздывания реакции на ранее изолированные команды."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from geometry_test import ROOT,read,wr

RUNS=ROOT.parent
def data(path):
    with np.load(path/'actors.npz') as z:
        motor=z['raw_actor'];body=z['body_request'];times=z['time_s']
    with np.load(path/'physics/trajectory.npz') as z:
        t=z['time_s'];ori=Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]])
        pos=z['camera_position_m'][0]
    return times,body,motor,t,ori,pos


def pair(cohort,tag,p,q):
    mt,b,m,t,r,x=data(p);at,c,n,tt,s,y=data(q)
    np.testing.assert_array_equal(mt,at);np.testing.assert_array_equal(t,tt)
    diff=np.flatnonzero(np.any(b!=c,axis=1))
    if not len(diff):return []
    k=diff[0];start=mt[k];before=t<=start+1e-8
    np.testing.assert_array_equal(x[before],y[before]);np.testing.assert_array_equal(m[:k],n[:k])
    np.testing.assert_array_equal(r[before].as_quat(),s[before].as_quat())
    # На этих траекториях отличается только запрос yaw, фактический 12D остаётся выходом актора.
    np.testing.assert_array_equal(b[:,:2],c[:,:2])
    az=(s.as_euler('ZYX')[:,0]-r.as_euler('ZYX')[:,0]+np.pi)%(2*np.pi)-np.pi
    el=s.as_euler('ZYX')[:,1]-r.as_euler('ZYX')[:,1]
    roll=(s.as_euler('ZYX')[:,2]-r.as_euler('ZYX')[:,2]+np.pi)%(2*np.pi)-np.pi
    out=[]
    for h in (.02,.1,.3):
        take=(t>=start-1e-8)&(t<=start+h+1e-8);ticks=(mt>=start-1.e-8)&(mt<start+h-1.e-8)
        diff_rot=(r[take].inv()*s[take]).magnitude()
        def deg(v):return float(np.degrees(max(abs(v[take]))))
        out.append(dict(cohort=cohort,contrast=tag,first_tick=int(k),horizon_ms=round(1000*h),
            measured_command_peak_rad_s=float(max(abs(b[ticks,2]-c[ticks,2]))),actual_yaw_peak_deg=deg(az),
            actual_pitch_peak_deg=deg(el),actual_roll_peak_deg=deg(roll),rotation_peak_deg=float(np.degrees(max(diff_rot))),
            optical_center_delta_mm=float(1000*max(np.linalg.norm(x[take]-y[take],axis=1))),
            actual_12d_changed_ticks=int(np.any(m[ticks]!=n[ticks],axis=1).sum())))
    return out

if __name__=='__main__':
    out=[]
    for fam in ('moving-target-deadline-dev','continuous-correction-dev','visual-correction-deadline-dev'):
        p=RUNS/('north-star-'+fam+'-v1');d=read(p/'design.json')
        for s in d['clips']:
            rt=s['clip_id']
            if fam=='visual-correction-deadline-dev':
                # На идентичных физических префиксах два противоположных информативных RGB меняют реальный yaw.
                for dur in (1,4):
                    out.extend(pair(fam,f'{rt}-L_vs_R_{dur}',p/'cases'/f'{rt}-L{dur}-base',p/'cases'/f'{rt}-R{dur}-base'))
            else:
                for arm in ('lag1','lag2','omit'):
                    out.extend(pair(fam,f'{rt}-base_vs_{arm}',p/'cases'/f'{rt}-base',p/'cases'/f'{rt}-{arm}'))
    wr('actuator-response.csv',out)
    for fam in sorted({a['cohort'] for a in out}):
        for h in (20,100,300):
            s=[v for v in out if v['cohort']==fam and v['horizon_ms']==h]
            print(fam,h,len(s),[round(max(r[k] for r in s),3) for k in ('measured_command_peak_rad_s','actual_yaw_peak_deg','actual_pitch_peak_deg','actual_roll_peak_deg','optical_center_delta_mm')])
