"""Пересчёт зарегистрированных геометрических доз и полного моторного знаменателя."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
NAMES = {'stream': 'continuous-correction-dev', 'moving': 'moving-target-deadline-dev',
         'pulse': 'visual-correction-deadline-dev', 'steady': 'frame-deadline-dev'}
ARMS = ('base', 'lag1', 'lag2', 'omit')


def folder(key):
    return RUNS / ('north-star-' + NAMES.get(key, key) + '-v1')


def read(path):
    return json.loads(path.read_text())


def fp(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def write_csv(name, rows):
    with (ROOT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def exact(yes, no, unknown):
    n = yes + no + unknown
    return {'confirmed': yes, 'failed': no, 'unknown': unknown, 'n': n,
            'sample': [yes/n, (yes+unknown)/n],
            'iid_95': [0 if yes==0 else beta.ppf(.025, yes, n-yes+1),
                       1 if no==0 else beta.ppf(.975, n-no+1, no)]}


def audit_sources():
    d = folder('moving')
    sys.path.insert(0,str(d))
    from measure import audit
    sys.path.insert(0,str(folder('pulse')))
    from optics_scene import Controller
    probes, full = [], []
    for fam in ('moving','stream'):
        d = folder(fam)
        design = read(d/'design.json')
        random_index = random.Random(design['rng_seeds']['frame'])
        for s in design['clips']:
            rid=s['clip_id']
            probe=random_index.randrange(60)
            assert probe == s['probe']
            path=d/'cases'/(rid+'-base')
            v=read(path/'branch.json')
            applied={r['selected']:r for r in v['applied'] if r['selected'] is not None}
            if fam=='moving':
                result=audit(design,s,'base','cases')
                truth=result['truth']
                observed=result['sensed']
            else:
                with np.load(path/'images.npz') as im:
                    images=im['enhanced']
                    ctrl=Controller()
                    for r in v['applied']:
                        if r['selected'] is not None:
                            f=r['selected']
                            assert fp(images[f])==v['frames'][f]['enh_sha']
                            assert ctrl.observe(images[f])==r['observation']
                truth=[None]*72
                observed=[None]*72
            with np.load(path/'actors.npz') as a, np.load(path/'physics/trajectory.npz') as ph:
                assert len(a['time_s'])==120 and len(v['frames'])==72
                np.testing.assert_array_equal(a['joint_target'],ph['joint_target_issued_rad'][0,1:])
                for f,fr in enumerate(v['frames']):
                    r=applied.get(f)
                    u=sign=known_correct=inferred_state=area=tx=None
                    if r is not None:
                        k=r['tick']
                        assert abs(a['time_s'][k]-r['actual_sim_s'])<1e-8 and fp(a['raw_actor'][k])==r['actor_sha']
                        assert fr['complete_s']<=r['actual_sim_s']+1e-9 and abs(r['actual_yaw']-a['body_request'][k,2])<1e-8
                    if fam=='moving':
                        u=observed[f]
                        g=truth[f]
                        area,tx=g['area'],g['x']
                        known_correct=None if area<25 else bool(u is not None and abs(tx-u)<=20.)
                        if r is not None and u is None:
                            assert r['u'] is None and a['body_request'][k-1,2]==a['body_request'][k,2]
                    else:
                        sign={'L':0,'R':2}[s['stream'][f]]
                        assert fr['source_ranks']==[sign]*24
                        if r is not None:
                            obs=r['observation'];u=obs['used_u']
                            known_correct=obs['rank']==sign
                            inferred_state=obs['current_rank']==sign and u is not None
                    if r is None: use='outside_motor_log'
                    elif fam=='moving' and u is None: use='held_no_coordinate'
                    elif known_correct is None: use='unverified_geometry'
                    elif not known_correct: use='no_correct_new_observation'
                    else: use='correct'
                    full.append(dict(family=fam,route=rid,frame=f,primary=f<60,probe=f==probe,center_s=fr['center_s'],
                        native_tick=None if r is None else k,actor_sha=None if r is None else r['actor_sha'],
                        received=r is not None,u=u,physical_signal_rank=sign,physical_area=area,physical_x=tx,
                        remembered_correct=inferred_state,use=use))
            probes.append((fam,rid,probe))
    return full,probes


def read_arms(fam,route,probe,src,name):
    rows = []
    for arm in ARMS:
        r=src[arm]
        if fam=='steady':
            refa,ar=r['reference_areas'],r['test_areas']
            ref=x=[]
            actual=r['probe_applied_tick']
            request=None if arm=='omit' else src['base']['probe_applied_tick']+ARMS.index(arm)
            # Не каждая доставка координаты была оптическим наведением.
            correct=not r['source_lost']
        else:
            met=r.get('meas',r.get('measurement'))
            refa,ar=met['areas_ref'],met['areas_test']
            ref,x=met['x_ref'],met['x_test']
            actual=r.get('actual_tick',r.get('actual_use_tick'))
            request=r.get('requested_tick',r.get('nominal_arrival_tick'))
            correct=r.get('admission')=='applied_correct' if 'admission' in r else r['source_correct'] and r['selected_rank']==src['base']['selected_rank']
        if fam=='steady':
            support=sum(min(a,b)>=25 for a,b in zip(refa,ar,strict=True))
            assert support==r['support']
            peak=r['peak_visible_error_px']
        else:
            delta=[abs(a-b) for a,b,ar1,ar2 in zip(ref,x,refa,ar,strict=True) if min(ar1,ar2)>=25]
            peak=max(delta,default=None)
            support=len(delta)
        # Исходный сенсорный префикс и реальный мотор каждой развилки.
        if fam!='steady':
            path=folder(fam)/'cases'/f'{name}-{arm}'
            b=read(path/'branch.json'); fs=b['frames']; a=b['applied']
            rec=next((t for t in a if t['selected']==probe),None)
            assert actual==(None if rec is None else rec['tick'])
            if rec is not None:
                with np.load(path/'actors.npz') as z:
                    assert fp(z['raw_actor'][actual])==rec['actor_sha'] and abs(z['time_s'][actual]-actual/50)<1e-8
                assert fs[probe]['complete_s']<=rec['actual_sim_s']+1e-8
            assert all(q['enh_sha']==w['enh_sha'] for q,w in zip(fs[:probe+1],read(folder(fam)/'cases'/(name+'-base')/'branch.json')['frames'][:probe+1],strict=True))
        rows.append(dict(family=fam,route=route,condition=name,probe=probe,arm=arm,slot=request,tick=actual,
                 age_ms=None if actual is None else 1000*(actual/50-(probe+.5)/30),correct=bool(correct and actual is not None),
                 support=support,peak_px=peak,decision=('pass' if peak<=4 else 'fail') if support==10 else 'unknown'))
    # Сначала штатный, затем каждый соседний слот до первого превышения. Изъятие отдельно.
    base,one,two,omit=rows
    kind='unidentified'
    last=first=None
    if base['correct'] and base['decision']=='pass' and all(r['support']==10 for r in rows) and omit['decision']=='fail':
        for r in rows[:3]:
            if r['decision']=='pass' and r['correct']:
                last=r['tick']
            elif r['decision']=='fail' and last is not None:
                first=r['slot']
                kind='direct' if r['correct'] and r['tick'] is not None else 'supersession'
                assert first==last+1
                break
            else: break
    for r in rows:
        def label(op):
            if r['tick'] is None: return 'unused'
            if not r['correct']: return 'unverified_or_wrong_input'
            if kind=='unidentified' or (kind=='supersession' and not op):return 'unknown'
            if r['tick']<=last:return 'timely'
            if r['tick']>=first:return 'late_applied'
            return 'unknown'
        r.update(bracket=kind,last_safe_tick=last,first_unsafe_slot=first,strict=label(False),operational=label(True))
    return rows


def interventions(probes):
    out=[]
    for fam,route,p in probes:
        c=read(folder(fam)/'results.json')['cases'][route]
        out.extend(read_arms(fam,route,p,c['conditions'],route))
    for route,s in read(folder('pulse')/'results.json').items():
        for regime,c in s['experiments'].items():
            out.extend(read_arms('pulse',route,s['probe'],c['conditions'],f'{route}-{regime}'))
    old=read(folder('steady')/'results.json')
    extra=read(folder('steady')/'target-result.json')
    old[str(extra['probe'])]=extra
    for key,s in old.items():
        out.extend(read_arms('steady','collider-02',int(key),s['arms'],'f'+key))
    return out


def summary(full,inter):
    out={}
    for fam in ('moving','stream'):
        cohorts={}
        for end in (60,72):
            group=[r for r in full if r['frame']<end and r['family']==fam]
            q=Counter(r['use'] for r in group)
            yes=sum(r['arm']=='base' and r['strict']=='timely' for r in inter if r['family']==fam)
            no=q['outside_motor_log']+q['held_no_coordinate']
            # Для потока знаков оценивается распознавание текущего нового знака.
            no+=q['no_correct_new_observation']
            cohorts[end]=dict(n=len(group),received=sum(r['received'] for r in group),states=dict(q),
                current_rank_and_u=sum(r['remembered_correct'] is True for r in group),
                strict_finite_population_counts=[yes,no,len(group)-yes-no],
                strict_finite_population_bounds=[yes/len(group),1-no/len(group)])
        arms={}
        for arm in ARMS:
            rows=[r for r in inter if r['family']==fam and r['arm']==arm]
            for mode in ('strict','operational'):
                c=Counter(r[mode] for r in rows)
                no=c['late_applied']+c['unused']
                arms[arm+'/'+mode]=dict(categories=dict(c),**exact(c['timely'],no,len(rows)-no-c['timely']))
        out[fam]=dict(census=cohorts,sample=arms)
    return out


def indirect():
    d=folder('live-confirm');phases=[(6,23.333333333333),(18,150.),(36,210.)];short=[]
    for s in read(d/'design.json')['clips']:
        p=d/s['clip_id']/'1000'/'motion_c-photon_c'
        fr=read(p/'vision/controller.json')['rows']
        ok=sum(r['used_s'] is not None and (r['used_s']-r['center_s'])*1000<=next(t for bound,t in phases if i<bound)+1e-5 for i,r in enumerate(fr))
        assert ok==read(p/'metrics.json')['on_time']
        short.append(dict(route=s['clip_id'],frames=len(fr),phase_on_time=ok))
    collider=[]; ds=folder('action-coverage'); original=folder('collider-scene-dev')
    with (ds/'windows.csv').open() as f:
        wins=[z for z in csv.DictReader(f) if z['removed_frames']=='1']
    for x in read(ds/'results.json'):
        route,arm=x['route'],x['arm']
        vis=original/'cases'/(route+'-'+arm)/'vision'
        rows=read(vis/'controller.json')
        ids={v['frame_id'] for v in rows['applied']}
        ws=[z for z in wins if z['route']==route and z['source']==arm]
        assert len(ws)==len(rows['rows'])==900
        changed={int(z['first_frame']) for z in ws if z['first_changed_motor_tick']}
        with np.load(vis/'all-actor-applications.npz') as z:
            acts=z['raw_actor_12']
            for v in rows['applied']:assert fp(acts[round(v['t']*50)])==v['action_sha256']
        valid=read(original/'validation'/f'{route}-{arm}.json')
        matched=valid['task']['true_applied_detected_near_centroid']
        missed_center=sum(n==0 for n in valid['geometry']['center_target_count'])
        collider.append(dict(geometric_confirmed_use=matched,empty_center=missed_center,route=route,arm=arm,planned=len(ws),visually_guided=len(ids),potential_first_motor_change=len(changed),
                    lost_but_changed=len(changed-ids),guided_unchanged=len(ids-changed)))
    burst=[]
    for stage in ('core','confirm'):
        for row in read(folder('moving-target-gap-dev')/(stage+'-results.json'))['routes']:
            for dose in row['stages']:
                met=dose['meas']
                burst.append(dict(stage=stage,route=row['route'],probe=row['probe'],dose=dose['dose'],support=met['support'],peak_px=met['peak_px'],decision=met['decision']))
    return dict(short_phase=short,collider=collider,burst=burst)


def main():
    full,probes=audit_sources()
    inter=interventions(probes)
    write_csv('nominal-frames.csv',full)
    write_csv('interventions.csv',inter)
    out=dict(summary=summary(full,inter),controls=indirect())
    (ROOT/'census.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    main()
