"""Механизм дозы: физический RGB, возраст фактически распознанного наблюдения и общая геометрия."""
import csv,importlib.util,math,sys
from pathlib import Path
import numpy as np
from measure import ROOT,PARENT,read,audit,as_json
sys.path.insert(0,str(ROOT.parent/'north-star-visual-correction-deadline-dev-v1'))
s=importlib.util.spec_from_file_location('deadline_metric',ROOT.parent/'north-star-visual-correction-deadline-dev-v1/score.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
D=read(ROOT/'design.json')
ARMS={0:'base',1:'omit',2:'gap2',4:'gap4',8:'gap8',24:'gap24'}
def center(i):return (i+.5)/30
def slot(i):return math.ceil((center(i)+.010)*50-1e-8)
def prefix(b,x,p):
    first=slot(p);mask=b['ph']['time_s']<=first/50+1e-8
    for k in ('time_s','measured_xyz','commanded_xyz','velocity_6d','q_xyzw'):
        np.testing.assert_array_equal(b['target'][k],x['target'][k])
    for k in ('imu','contacts_n','joints','camera_position_m','camera_orientation_wxyz'):
        np.testing.assert_array_equal(b['ph'][k][0,mask],x['ph'][k][0,mask])
    for k in ('raw_actor','joint_target','body_request'):
        np.testing.assert_array_equal(b['act'][k][:first],x['act'][k][:first])
    for i in range(p+1):
        for k in ('raw_sha','enh_sha','linear_sha','target_samples_sha'):
            assert x['fr'][i][k]==b['fr'][i][k],(i,k)
def mark(x,i):
    if i is None:return None
    return dict(frame=i,tick=x['selected'][i],center_s=center(i),applied_s=x['selected'][i]/50)
def freshness(x,p,n):
    start=center(p);end=start+.3
    selected=x['selected'];known=[i for i in selected if x['truth'][i]['area']>=25 and x['sensed'][i] is not None and abs(x['sensed'][i]-x['truth'][i]['x'])<=20.]
    before=lambda a:max((i for i in a if i<p),default=None)
    after=lambda a:min((i for i in a if i>=p+n),default=None)
    assert all(i not in selected for i in range(p,p+n))
    prev,nxt=before(known),after(known);first_raw=after(selected);last_raw=before(selected)
    assert first_raw==p+n and all(not row['older'] for row in x['rec'])
    left=mark(x,prev);right=mark(x,nxt)
    ages=[]
    prior=[i for i in known if selected[i]/50<start-1e-9];last=prior[-1] if prior else None
    missing_last_at_start=last is None
    for i in known:
        t=selected[i]/50
        if t<start-1e-9 or t>end+1e-9:continue
        if last is not None:ages.append(t-center(last))
        last=i
    if last is not None:ages.append(end-center(last))
    return dict(last_correct_before=left,first_correct_after=right,first_actual_after=mark(x,first_raw),last_actual_before=mark(x,last_raw),
         fresh_superseded=0,complete_age_support=not missing_last_at_start,
         max_known_age_in_300ms_ms=max(ages)*1000 if ages else None,age_at_first_correct_ms=(right['applied_s']-left['center_s'])*1000 if left and right else None,
         gap_between_correct_writes_ms=(right['applied_s']-left['applied_s'])*1000 if left and right else None,
         gap_between_any_writes_ms=(selected[first_raw]-selected[last_raw])*20 if last_raw is not None else None,
         first_return_from_onset_ms=(selected[first_raw]/50-start)*1000,
         extra_unrecognized_return_frames=(nxt-first_raw if nxt is not None else None))
def metric(x,b,p):
    for z in (b,x):z['geo']=[[(g['area'],g['x'])] for g in z['truth'][p:p+10]]
    v=m.metric(x,b,0,p)
    v['verified_result']='exceeds' if v['peak_px'] is not None and v['peak_px']>4 else ('within' if v['support']==10 else 'unknown')
    return v
def source_path(route,dose,stage):
    if stage=='confirm':return ROOT/'confirm'
    if stage=='positive' and dose==0:return PARENT/'calibration'
    if stage=='core' and dose<=1:return PARENT/'cases'
    return ROOT/'core'
def stage(name):
    if name=='core':return D['clips'][:6]
    if name=='positive':return D['clips'][6:7]
    return D['clips'][7:]
def route_score(r,name,rows):
    p=r['probe'];ds=(0,24) if name=='positive' else (0,1,2,4,8);out=[]
    ref=audit(D,r,'base',source_path(r,0,name))
    for n in ds:
        a=ARMS[n];x=ref if n==0 else audit(D,r,a,source_path(r,n,name))
        prefix(ref,x,p);v=metric(x,ref,p);fresh=freshness(x,p,n);k0=slot(p);k1=slot(p+n)
        if n:
            hold=x['act']['body_request'][k0:k1,2]
            assert np.all(hold==(x['act']['body_request'][k0-1,2] if k0 else 0.))
        pre_count=sum(rr['selected'] is not None for rr in x['rec'][k0:k1]);assert pre_count==0
        for j in range(10):rows.append(dict(stage=name,route=r['clip_id'],dose=n,frame=p+j,
            ref_area=v['areas_ref'][j],area=v['areas_test'][j],ref_x=v['x_ref'][j],x=v['x_test'][j]))
        conditions=dict(dose=n,actual_held_motor_slots=k1-k0,tail_centers_after_block=72-p-n,
              fresh=fresh,meas=v,source=r['clip_id']+'-'+a,measured_health=x['stats'])
        if name=='positive':
            last=min(71,p+n+9);q=[i for i in range(p,last+1) if x['truth'][i]['area']>=25 and ref['truth'][i]['area']>=25]
            conditions['whole_block_secondary']=dict(through_frame=last,support=len(q),possible=last-p+1,
                peak_px=max((abs(x['truth'][i]['x']-ref['truth'][i]['x']) for i in q),default=None))
        out.append(conditions)
    return dict(route=r['clip_id'],probe=p,stages=out)
def main(name):
    rows=[];res=[route_score(r,name,rows) for r in stage(name)]
    as_json(ROOT/(name+'-results.json'),dict(stage=name,routes=res))
    with (ROOT/(name+'-centers.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    import sys
    main(sys.argv[1])
