"""Все назначенные кадры движущейся метки и все исходы допуска."""
import csv,importlib.util,math,sys
import numpy as np
from measure import ROOT,read,audit,as_json
from world import render

OLD=ROOT.parent/'north-star-visual-correction-deadline-dev-v1'
sys.path.insert(0,str(OLD))
spec=importlib.util.spec_from_file_location('paired_physical_motion',OLD/'score.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
D=read(ROOT/'design.json');A=('base','lag1','lag2','omit')

def one(r,rows):
    p=r['probe'];c=(p+.5)/30
    z={a:audit(D,r,a,'cases') for a in A};b=z['base'];tick=math.ceil((c+.010)*50-1e-8);mask=b['ph']['time_s']<=tick/50+1e-9
    for d in z.values():
        d['geo']=[[(g['area'],g['x'])] for g in d['truth'][p:p+10]]
        for k in ('camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n'):
            np.testing.assert_array_equal(d['ph'][k][0,mask],b['ph'][k][0,mask])
        for k in ('raw_actor','joint_target','body_request'):np.testing.assert_array_equal(d['act'][k][:tick],b['act'][k][:tick])
        for k in ('time_s','measured_xyz','velocity_6d','q_xyzw','commanded_xyz'):np.testing.assert_array_equal(d['target'][k],b['target'][k])
        for i in range(p+1):
            for key in ('raw_sha','enh_sha','linear_sha','target_samples_sha'):assert b['fr'][i][key]==d['fr'][i][key]
    t=b['target']['time_s'];xyz=b['target']['measured_xyz'];speed=np.diff(xyz[:,1].astype(float))/.005
    out=dict(probe=p,center_s=c,baseline_detected_u=b['sensed'][p],baseline_target_x=b['truth'][p]['x'],baseline_target_area=b['truth'][p]['area'],
             target_lateral_speed_at_probe_m_s=float(np.interp(c,(t[1:]+t[:-1])/2,speed)),native=b['stats'],conditions={})
    for arm,d in z.items():
        g=d['truth'][p];u=d['sensed'][p]
        correct=None if g['area']<25 else bool(u is not None and abs(u-g['x'])<=20)
        used=d['selected'].get(p);sup=d['dropped'].get(p)
        assigned=None if arm=='omit' else tick+dict(base=0,lag1=1,lag2=2)[arm]
        if used is None and arm=='omit':status='withheld'
        elif used is None and sup is not None:status='superseded'
        elif used is not None and correct:status='applied_correct'
        elif used is not None and correct is False:status='unrecognized'
        else:status='unresolved_ingress'
        m=old.metric(d,b,0,p)
        out['conditions'][arm]=dict(actual_tick=used,requested_tick=assigned,superseded_tick=sup,
             actual_age_ms=None if used is None else 1000*(used/50-c),slot_age_ms=None if assigned is None else 1000*(assigned/50-c),
             admission=status,source_correct=correct,meas=m,observed_centroid_u=u)
        for j in range(10):rows.append(dict(route=r['clip_id'],arm=arm,probe=p,frame=p+j,ref_x=m['x_ref'][j],x=m['x_test'][j],ref_area=m['areas_ref'][j],area=m['areas_test'][j]))
    v=out['conditions'];dv=[v[a]['meas']['decision'] for a in A]
    if v['base']['admission']!='applied_correct':oc='unrecognized_or_unused'
    elif 'incomplete' in dv:oc='missing_geometry'
    elif dv[0]!='pass':oc='invalid_baseline'
    elif dv[3]=='pass':oc='nonmonotone' if 'fail' in dv else 'not_identified_omission_passes'
    elif any(v[a]['admission']=='applied_correct' and v[a]['meas']['decision']=='fail' for a in ('lag1','lag2')):oc='finite_applied'
    elif any(v[a]['admission']=='superseded' and v[a]['meas']['decision']=='fail' for a in ('lag1','lag2')):oc='supersession_bound'
    else:oc='unresolved'
    out['outcome']=oc
    return out
if __name__=='__main__':
    rows=[]
    res={r['clip_id']:one(r,rows) for r in D['clips']}
    from collections import Counter
    as_json(ROOT/'results.json',dict(assigned=6,counts=dict(Counter(v['outcome'] for v in res.values())),cases=res))
    with (ROOT/'centers.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
