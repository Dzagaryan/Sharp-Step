"""Общая угловая шкала, функциональные дозы и наблюдаемые границы для каждого регулятора."""
import hashlib,importlib.util,json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import common_clock as comm
from common_clock import ROOT,SOURCE,PRIOR,read,src,schedule

D=read(ROOT/'design.json')
spec=importlib.util.spec_from_file_location('previous_deadline_rules',PRIOR/'score_clock.py')
old=importlib.util.module_from_spec(spec)
with patch.object(comm,'probes',None,create=True):
    spec.loader.exec_module(old)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda:stream.read(2**20),b''):h.update(b)
    return h.hexdigest()

def bounds(cells):
    b=cells['clone'];o=cells['X']
    if not b['source_correct'] or not b['at_use_correct']:
        return dict(type='unknown',reason='original_without_verified_coordinate')
    if o['harm_label']=='within' and any(r['harm_label']=='harmful' for k,r in cells.items() if k in ('1','2')):
        return dict(type='unknown',reason='harmful_delay_but_safe_omission')
    if o['harm_label']!='harmful':
        return dict(type='unknown',reason='incomplete_visibility_on_omission' if o['harm_label']=='unknown' else 'omission_within_task_tolerance')
    doses=[b,cells['1']]+([cells['2']] if '2' in cells else [])
    if any(x['harm_label']=='unknown' for x in doses):
        return dict(type='unknown',reason='incomplete_visibility_for_timed_dose')
    last_good=None;bracket=None
    for x in doses:
        if x['harm_label']=='within' and x['applied_tick'] is not None and x['source_correct'] and x['at_use_correct']:
            if bracket:return dict(type='unknown',reason='nonmonotone_delivered_doses')
            last_good=x
        elif x['harm_label']=='harmful' and last_good and (x['applied_tick'] is not None or x['superseded']) and not bracket:
            bracket=dict(type='direct' if x['applied_tick'] is not None else 'arbitration',lower_tick=last_good['applied_tick'],upper_tick=x['due_tick'],lower_ms=last_good['native_age_ms'],upper_ms=1000*(x['due_tick']/50-(x['frame']+.5)/30),upper_correct_coordinate=x['at_use_correct'])
    return bracket or dict(type='unknown',reason='no_adjacent_harmful_dose')

def clone(rid,policy):
    s=src(rid,policy);dst=ROOT/'cases'/f'{rid}-{policy}-clone'
    files=['actors.npz','physics/trajectory.npz','physical-target.npz','vision/frames.npz','vision/motor-rgb.npz']
    for name in files:old.equal_array_set(s/name,dst/name)
    assert digest(s/'vision/adc14.npy')==digest(dst/'vision/adc14.npy')
    first,second=[read(x/'events.json') for x in (s,dst)]
    for a,b in zip(first['acts'],second['acts'],strict=True):
        for k in ('selected','released','features','marker','risk','trigger','ordinary','yaw','centroid','control_uv'):
            assert a[k]==b[k],(rid,policy,k,a['tick'])
    return dict(physics_steps=497,all_motor_12d=124,received_rgb=sum(a['selected'] is not None for a in first['acts']),sharp_radiance_witnesses_equal=all(a['linear_sha']==b['linear_sha'] for a,b in zip(first['frames'],second['frames'],strict=True)),identical_arrays=files)

def compare_methods(rid):
    paths=[src(rid,p) for p in ('hold','linear')]
    acts=[read(x/'events.json')['acts'] for x in paths]
    with np.load(paths[0]/'actors.npz') as x,np.load(paths[1]/'actors.npz') as y:
        diff={k:int(np.flatnonzero((x[k]!=y[k]).any(axis=1))[0]) for k in ('body_request','raw_actor','joint_target')}
    times={}
    with np.load(paths[0]/'physics/trajectory.npz') as x,np.load(paths[1]/'physics/trajectory.npz') as y:
        for k in ('camera_position_m','camera_orientation_wxyz','joints','imu','contacts_n'):
            t=x['time_s'];times[k]=float(t[np.flatnonzero((x[k][0]!=y[k][0]).any(axis=1))[0]])
    with np.load(paths[0]/'vision/frames.npz') as x,np.load(paths[1]/'vision/frames.npz') as y:
        first_raw=next(i for i in range(72) if not np.array_equal(x['raw'][i],y['raw'][i]))
    return dict(first_unequal_motor_tick=diff,first_unequal_physics_s=times,first_unequal_rgb=first_raw,
                events_by_method=[[{'frame':a['selected'],'motor_tick':a['tick']} for a in s if a['trigger']] for s in acts])

def main():
    result={'routes':{},'between_policies':{},'health':{}}
    for rid,arm in D['assignments']:
        fn=ROOT/'scores'/f'{rid}-{arm}.json';z=read(fn)
        result['health'][f'{rid}-{arm}']={k:z[k] for k in ('rtf','p95_debt','end_debt','fps','qualified','receipts','primary_receipts','primary_visible','common_p95','observed_p95')}
    for clip in D['clips']:
        rid=clip['clip_id'];result['between_policies'][rid]=compare_methods(rid)
        for policy in ('hold','linear'):
            key=rid+'-'+policy;source=src(rid,policy);acts=read(source/'events.json')['acts']
            z0=read(ROOT/'scores'/f'{key}-clone.json')
            groups={}
            for name,prefix in [('event','e'),('uniform','u'),('sentinel','s')]:
                f=D['probes'][key][name]
                if f is None:continue
                k0=next((a['tick'] for a in acts if a['selected']==f),None)
                if k0 is None:
                    groups[name]=dict(frame=f,unreceived=True);continue
                cs={}
                for dose,arm in ([('clone','clone'),('1',prefix+'1'),('X',prefix+'X')]+([('2','e2'),('pc','pc')] if name=='event' else [])):
                    z=read(ROOT/'scores'/f'{key}-{arm}.json')
                    with patch.object(old,'ROOT',ROOT):
                        cs[dose]=old.condition(key,arm,f,k0,z0,z,D)
                    cs[dose]['eligible_at_use_corrected']=z['frames'][f]['at_use_correct']
                    crossing=next((r for r in cs[dose]['centers'] if r.get('absolute_tracking_worsening_original_px',0)>4.),None)
                    cs[dose]['first_observed_harm_frame']=None if crossing is None else crossing['i']
                    cs[dose]['first_observed_harm_after_center_ms']=None if crossing is None else (crossing['i']-f)*1000/30

                with np.load(source/'wall-clock.npz') as w:
                    host_c=float(np.interp((f+.5)/30,w['time_s'],w['host_s']))
                groups[name]=dict(frame=f,original_tick=k0,original_natural_host_ms=1000*(acts[k0]['applied_host']-host_c),original_risk=acts[k0]['risk'],original_trigger=acts[k0]['trigger'],doses=cs,deadline=bounds(cs))
            valid={r['i'] for r in z0['frames'][:60] if r['correct'] and r['at_use_correct']}
            direct={g['frame'] for g in groups.values() if g.get('deadline',{}).get('type')=='direct'} & valid
            arbitration={g['frame'] for g in groups.values() if g.get('deadline',{}).get('type')=='arbitration'} & valid
            result['routes'][key]=dict(clone=clone(rid,policy),groups=groups,flow=dict(planned=60,fresh_source_and_use=len(valid),confirmed_direct_ids=sorted(direct),confirmed_arbitration_ids=sorted(arbitration),bounds_direct=[len(direct),len(valid)]))
    return result
if __name__=='__main__':
    r=main();dest=ROOT/'results.json'
    if '--check' in sys.argv:assert read(dest)==r
    else:dest.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
