"""Route-matched estimates with independent route as the t-interval unit."""
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import t
from window_schedule import absolute,POLICIES

HERE=Path(__file__).resolve().parent
read,save=absolute.read,absolute.save
BASELINES=[p+'_'+f for p in ('S','F2','F8') for f in ('raw','photon')]
ARCH='GS8_motion_photon'
METHODS=[p+'_'+f for p in POLICIES for f in ('raw','photon')]+[ARCH]
METRICS=('full','crop','epe','retention')
C='C_active_photon'


def interval(x):
    x=np.asarray(x);n=len(x);m=float(x.mean())
    se=float(x.std(ddof=1)/np.sqrt(n))
    return dict(mean=m,n=n,lower95=m-float(t.ppf(.95,n-1))*se,
                ci95=[m-float(t.ppf(.975,n-1))*se,m+float(t.ppf(.975,n-1))*se],
                lower95_family6=m-float(t.ppf(1-.05/6,n-1))*se,sd=float(x.std(ddof=1)))


def scheduling(schedules):
    out={};buckets={'before':lambda i:i<=35,'onset':lambda i:i in (36,37),'later':lambda i:i>=38}
    for name,criterion in [('all',lambda n:True),('turn',lambda n:'hold' not in n),('hold',lambda n:'hold' in n)]:
        included=[row for s in schedules if criterion(s['case']) for row in s['rows']]
        groups={}
        for band,allowed in buckets.items():
            data=[r for r in included if allowed(r['frame_id'])]
            groups[band]=dict(n=len(data),short={a:sum(r['choices'][a]['ms']==2 for r in data) for a in POLICIES},
                active_overrides=sum(r['choices']['C_active']['plan_override'] for r in data),
                active_sensor_ready=sum(r['choices']['S']['sensor_ready'] for r in data))
        out[name]=groups
    sensor_frames={k:sorted(set(next(r['frame_id'] for r in s['rows'] if r['source_latest'][k]['sample_after_onset']) for s in schedules)) for k in ('imu','joint_encoders','stance')}
    counts_by_frame={}
    for i in range(30,48):
        for group,predicate in [('hold',lambda n:'hold' in n),('turn',lambda n:'hold' not in n)]:
            rows=[r for s in schedules if predicate(s['case']) for r in s['rows'] if r['frame_id']==i]
            counts_by_frame[f'{i}-{group}']={a:sum(r['choices'][a]['ms']==2 for r in rows) for a in POLICIES}
    return dict(groups=out,first_frame_with_post_onset_measurement=sensor_frames,by_frame=counts_by_frame,
                ledger_packets_verified=sum(s['ledger_rows_verified'] for s in schedules))


def window(data, start):
    rows=[d['windows'][str(start)] for d in data]; ncases=len(rows)
    supports=[r['eligible'] for r in rows];n_ok=sum(n>0 for n in supports)
    routes={}
    for case,win in zip(data,rows):
        route=case['case'].rsplit('-',1)[0]
        routes.setdefault(route,[]).append(win)
    assert all(len(x)==3 for x in routes.values()) and len(routes)==12
    summary={};route_means={}
    for method in METHODS:
        means={}
        for route,siblings in routes.items():
            means[route]={}
            for k in METRICS:
                arr=[r['arms'][method][k] for r in siblings]
                means[route][k]=float(np.mean(arr)) if None not in arr else None
        route_means[method]=means
        vals={}
        for k in METRICS:
            eligible=[v[k] for v in means.values() if v[k] is not None]
            vals[k]=interval(eligible) if len(eligible)>1 else None
        observed=[r['arms'][method]['epe'] for r in rows if r['eligible']]
        vals['assigned_epe_bounds']=[sum(observed)/ncases,(sum(observed)+2*(ncases-n_ok))/ncases]
        vals['retained']=sum(r['arms'][method]['retained'] for r in rows)
        summary[method]=vals
    eligible=[]; comparisons={}
    for method in METHODS:
        vals={}
        for key in METRICS:
            vals[key]=interval([(ref[key]-cur[key] if key=='epe' else cur[key]-ref[key])
                for rid,cur in route_means[C].items() for ref in [route_means[method][rid]] if cur[key] is not None and ref[key] is not None])
        vals['comparator_qualifies']=vals['full']['mean']<=.10 and vals['crop']['mean']<=.10 and vals['retention']['mean']<=.03
        vals['candidate_qualifies_on_mean']=vals['full']['mean']>=-.10 and vals['crop']['mean']>=-.10 and vals['retention']['mean']>=-.03
        vals['candidate_qualifies_on_lower95']=vals['full']['lower95']>=-.10 and vals['crop']['lower95']>=-.10 and vals['retention']['lower95']>=-.03
        if vals['comparator_qualifies'] and method in BASELINES: eligible.append(method)
        comparisons[method]=vals
    strongest=lambda names:min(names,key=lambda a:summary[a]['epe']['mean']) if names else None
    best=strongest(BASELINES);best_eligible=strongest(eligible);overall=strongest(BASELINES+[ARCH])
    strict=bool(ncases==n_ok and all(comparisons[m]['epe']['lower95']>.020 for m in BASELINES) and comparisons[best]['candidate_qualifies_on_lower95'])
    return dict(start=start,cases=ncases,route_count=len(routes),supported_cases=n_ok,eligible=sum(supports),
        candidates=sum(r['candidates'] for r in rows),geometrically_visible=sum(r['geometric'] for r in rows),all=summary,
        comparisons_against_C=comparisons,eligible_comparators=eligible,strongest_all=best,strongest_eligible=best_eligible,
        strongest_including_archived=overall,route_means=route_means,strict_pass=strict)


def main():
    data=[read(p) for p in sorted((HERE/'scores').glob('*.json'))]
    schedules=[read(p) for p in sorted((HERE/'schedules').glob('*.json'))]
    assert len(data)==len(schedules)==36
    save(HERE/'results.json',dict(allocations=scheduling(schedules),windows={start:window(data,start) for start in (36,30)}))

if __name__=='__main__':main()
