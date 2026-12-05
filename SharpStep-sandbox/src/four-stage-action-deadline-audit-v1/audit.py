"""Search original motor RGB and 12D logs for isolated deadline witnesses."""
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
CURRENT=['four-stage-rates-live-v1','four-stage-rates-live-slowall-v1','four-stage-rates-live-50hz-v1']
LEGACY=['north-star-rsfull-single-frame-clock-dev-v1','north-star-half-individual-clock-dev-v1',
        'north-star-continuous-correction-dev-v1','north-star-visual-correction-deadline-dev-v1',
        'north-star-anticipation-individual-clock-dev-v1','north-star-ready-point-deadline-dev-v1',
        'north-star-moving-target-deadline-dev-v1']
IDS=tuple(range(6,66))


def csvwrite(name,rows):
    with (HERE/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def targets(p):
    with np.load(p/'actors.npz') as z:
        return z['joint_target']


def current(name):
    groups={};binds=[];pairs=[]
    for p in sorted((RUNS/name/'cases').glob('*')):
        if not p.is_dir():continue
        events=json.loads((p/'events.json').read_text())
        clip=json.loads((p/'physics/metadata.json').read_text())['clip_id']
        arm=p.name.removeprefix(clip+'-')
        frames={f['frame']:f for f in events['frames']}
        applied={a['selected']:int(a['tick']) for a in events['acts'] if a['selected'] is not None}
        with np.load(p/'vision/motor-rgb.npz') as z:
            hr={int(i):sha256(v).digest() for i,v in zip(z['frame_id'],z['rgb'],strict=True)}
        assert all(i in hr for i in applied)
        assert set(IDS)<=frames.keys()
        for i in IDS:
            binds.append(dict(suite=name,clip=clip,arm=arm,frame=i,center_s=frames[i]['center_s'],
                applied_tick=applied.get(i),rgb_sha256=hr[i].hex() if i in applied else None,direct_deadline=False,
                timely_lower=0,timely_upper=int(i in applied)))
        groups.setdefault(clip,{})[arm]=(applied,hr,targets(p),frames)
    for clip,treatments in groups.items():
        for (a,(a1,ha,qa,fa)),(b,(b1,hb,qb,fb)) in combinations(treatments.items(),2):
            assert qa.shape==qb.shape
            changed=np.where(np.any(qa!=qb,axis=1))[0]
            first=int(changed[0]) if len(changed) else len(qa)
            both=[i for i in IDS if i in a1 and i in b1]
            diff=[i for i in both if a1[i]!=b1[i]]
            assert all(fa[i]['center_s']==fb[i]['center_s'] for i in both)
            same_rgb=[i for i in diff if ha[i]==hb[i]]
            matched_prefix=[i for i in same_rgb if first>=min(a1[i],b1[i])]
            rest_admissions=lambda i:{j:a1.get(j)==b1.get(j) for j in IDS if j!=i}
            isolates=[i for i in matched_prefix if all(rest_admissions(i).values())]
            pairs.append(dict(suite=name,clip=clip,arm1=a,arm2=b,assigned=len(IDS),used_both=len(both),
                different_tick=len(diff),different_tick_same_motor_rgb=len(same_rgb),
                different_tick_same_rgb_and_prior_12d=len(matched_prefix),same_other_frame_ticks=len(isolates)))
    return binds,pairs


def load(name):return json.loads((RUNS/name/'results.json').read_text())


def simplify(c):
    return c['applied_tick'],c['native_age_ms'],c['max_absolute_tracking_worsening_px']


def legacy():
    witnesses=[];overview=[]
    def line(name,route,kind,frame,b,l,j0,j1,image=None):
        t0,age0,err0=b;t1,age1,err1=l
        assert err0<=4<err1 and t1==t0+1
        divergence=np.where(np.any(j0!=j1,axis=1))[0]
        assert len(divergence) and (divergence[0]>=t0-1)
        witnesses.append(dict(suite=name,clip=route,cohort=kind,frame=frame,base_tick=t0,delayed_tick=t1,
            accepted_native_age_ms=age0,failed_native_age_ms=age1,registered_harm_base_px=err0,registered_harm_late_px=err1,
            first_different_12d_index=int(divergence[0]),joint_target_ticks_changed=len(divergence),
            action_prefix_exact_before_base_tick=bool(np.array_equal(j0[:t0],j1[:t0])),same_motor_rgb=image))
    for n in LEGACY[:2]:
        half='half-individual' in n
        data=load(n)
        groups=data['routes'] if half else data
        for group in ['event','uniform']:
            total=tested=direct=0
            for rid,r in groups.items():
                total+=1
                v=r['groups' if half else 'branches'][group]
                if not v:continue
                tested+=1
                deadline=v['deadline' if half else 'functional_deadline']
                if deadline['type']!='direct':continue
                direct+=1;cs=v['doses' if half else 'conditions']
                b=cs['clone' if half else 'base'];late=cs['1' if half else 'lag1']
                assert b['n_joint_visible']==late['n_joint_visible']==10 and b['source_correct'] and late['source_correct']
                cases=RUNS/n/'cases';stem=rid+('-half' if half else '')
                pb=cases/(stem+'-clone');pl=cases/(stem+'-e1');i=v['frame']
                def img(p):
                    with np.load(p/'vision/motor-rgb.npz') as z:
                        mask=(z['frame_id']==i)
                        assert mask.sum()==1
                        return z['rgb'][mask][0]
                identical=np.array_equal(img(pb),img(pl));assert identical
                line(n,rid,group,i,simplify(b),simplify(late),targets(pb),targets(pl),identical)
            overview.append(dict(suite=n,cohort=group,assigned_starts=total,observed_probes=tested,direct=direct))
    for n in LEGACY[2:4]:
        d=load(n)
        if 'continuous' in n:
            work=[(r,'uniform',v['probe'],v['conditions']) for r,v in d['cases'].items() if v['outcome']=='finite_applied']
            total=len(d['cases'])
        else:
            work=[(r,k,v['probe'],g['conditions']) for r,v in d.items() for k,g in v['experiments'].items() if g['outcome']=='applied_late_failure']
            total=sum(len(v['experiments']) for v in d.values())
        overview.append(dict(suite=n,cohort='uniform' if 'continuous' in n else 'cue conditions',assigned_starts=len(d['cases']) if 'continuous' in n else len(d),
                             observed_probes=total,direct=len(work)))
        for rid,group,i,c in work:
            cue=group!='uniform';conv=lambda x:(x['actual_use_tick' if cue else 'actual_tick'],x['actual_age_ms'],x['measurement' if cue else 'meas']['peak_px'])
            stem=rid+'-'+group if cue else rid
            base=RUNS/n/'cases'/(stem+'-base');lag=RUNS/n/'cases'/(stem+'-lag1')
            # Older signs keep the camera image per frame in images.npz. Its enhanced and received RGB
            # are witnessed by scorer/branch; other schemas intentionally remain explicit in CSV.
            hashpair=[]
            for folder,cond in [(base,c['base']),(lag,c['lag1'])]:
                record=json.loads((folder/'branch.json').read_text())
                tick=conv(cond)[0]
                assert record['applied'][tick]['selected']==i
                with np.load(folder/'images.npz') as images:
                    h=sha256(images['enhanced'][i]).hexdigest()
                assert h==record['frames'][i]['enh_sha']
                hashpair.append(h)
            identical=hashpair[0]==hashpair[1];assert identical
            line(n,rid,group,i,conv(c['base']),conv(c['lag1']),targets(base),targets(lag),identical)
    for n in LEGACY[4:]:
        d=load(n)
        if 'anticipation-' in n:
            total=len(d['probes']);nfinite=sum(v['kind'] not in ['unknown'] for v in d['probes'].values())
            assert nfinite==0
            overview.append(dict(suite=n,cohort='uniform',assigned_starts=total,observed_probes=total,direct=0))
        elif 'ready-point' in n:
            for s in ['random','sensitive']:
                sample=d[s];overview.append(dict(suite=n,cohort=s,assigned_starts=sample['denominator'],observed_probes=sample['tested'],direct=sample['bounded']))
        else:
            sample=d['cases'];overview.append(dict(suite=n,cohort='uniform',assigned_starts=len(sample),observed_probes=len(sample),direct=sum(v['outcome']=='finite_applied' for v in sample.values())))
    return witnesses,overview


def main():
    inputs=[];pair_rows=[]
    for n in CURRENT:
        r,c=current(n);inputs+=r;pair_rows+=c
    csvwrite('current-frame-eligibility.csv',inputs)
    csvwrite('current-pair-intersections.csv',pair_rows)
    w,coverage=legacy()
    csvwrite('archival-direct-witnesses.csv',w);csvwrite('archival-cohorts.csv',coverage)
    summary={}
    for name in CURRENT:
        b=[r for r in inputs if r['suite']==name];pairs=[r for r in pair_rows if r['suite']==name]
        summary[name]=dict(cases=len({(r['clip'],r['arm']) for r in b}),assigned=len(b),applied=sum(r['applied_tick'] is not None for r in b),
            direct_deadline_labels=sum(r['direct_deadline'] for r in b),
            bounds_pct=[100*sum(r[k] for r in b)/len(b) for k in ['timely_lower','timely_upper']],
            pair_counts={k:sum(r[k] for r in pairs) for k in list(pairs[0])[4:]})
    out=dict(four_stage=summary,archive=coverage,witnesses=w)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()
