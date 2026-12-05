"""One paired contrast per physical start, equal weights for all three maneuvers."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
MODES=['H_base','H_rec','HP_base','HP_rec','F8_base','F8_rec','raw8']
METRICS=['epe','retention','full','crop8']
def read(p):return json.loads(p.read_text())
def write(p,obj):p.write_text(json.dumps(obj,indent=1,sort_keys=True,allow_nan=False)+'\n')
def describe(vals):
    a=np.array(list(vals.values()))
    m=float(a.mean());w=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
    return dict(n=len(a),mean=m,ci=[m-w,m+w],starts=vals)
def summarize(src,dest):
    rows=[read(p) for p in sorted(src.glob('*.json'))];assert len(rows)==36
    groups={r['route']:[s for s in rows if s['route']==r['route']] for r in rows}
    assert len(groups)==12 and all({s['branch'] for s in rr}=={'hold','negative','positive'} for rr in groups.values())
    signs={'epe':-1,'retention':1,'full':1,'crop8':1}
    stats={};contrasts={};interactions={}
    for support in ['common','visible']:
        def datum(r,mode,k):
            target=r['modes'][mode]
            return target[support][k] if k in ('epe','retention') else target[k]
        stats[support]={};contrasts[support]={}
        for a in MODES:
            stats[support][a]={k:describe({g:np.mean([datum(x,a,k) for x in rr]).item() for g,rr in groups.items()}) for k in METRICS}
        for a,b in itertools.permutations(MODES,2):
            key=a+' vs '+b
            contrasts[support][key]={k:describe({g:float(np.mean([(datum(x,a,k)-datum(x,b,k))*signs[k] for x in rr])) for g,rr in groups.items()}) for k in METRICS}
        interactions[support]={}
        for k in METRICS:
            def effect(x):
                drec=datum(x,'HP_rec',k)-datum(x,'H_rec',k)
                dbase=datum(x,'HP_base',k)-datum(x,'H_base',k)
                return signs[k]*(drec-dbase)
            interactions[support][k]=describe({g:float(np.mean([effect(x) for x in rr])) for g,rr in groups.items()})
    thresholds=dict(epe=.02,retention=-.03,full=-.10,crop8=-.10)
    gates={}
    for b in MODES:
        if b=='HP_rec':continue
        vals=contrasts['common']['HP_rec vs '+b];gates[b]={k:dict(point=vals[k]['mean']>=v,lower=vals[k]['ci'][0]>=v) for k,v in thresholds.items()}
    coverage=dict(physical_starts=len(groups),branches=len(rows),primary_frames=432,common_warmup_frames=216,
                  native_donor_transitions=sum(len(row['native_f8_previous_slack_ms'])-1 for row in rows),
                  minimum_native_F8_predecessor_slack_ms=min(min(row['native_f8_previous_slack_ms'][1:]) for row in rows),
                  detected=sum(r['detected'] for r in rows),visible=sum(r['visible'] for r in rows),eligible=sum(r['eligible'] for r in rows),
                  supported_branches=sum(r['eligible']>0 for r in rows),retained_counts={k:sum(r['modes'][k]['common']['retained'] for r in rows) for k in MODES})
    # Track how long different prior histories influence RGB after both exposure schedules agree.
    divergence={}
    for frame in range(36,48):
        k=frame-30
        divergence[frame]=dict(pre=sum(row['traces']['HP_base'][k]['ms']!=row['traces']['H_base'][k]['ms'] for row in rows),
                               base=sum(row['traces']['HP_base'][k]['output_sha']!=row['traces']['H_base'][k]['output_sha'] for row in rows),
                               recursive=sum(row['traces']['HP_rec'][k]['output_sha']!=row['traces']['H_rec'][k]['output_sha'] for row in rows))
    write(dest,dict(coverage=coverage,stats=stats,contrasts=contrasts,interaction=interactions,gates=gates,divergence=divergence))
def timing(src,dest):
    allrows=[read(p) for p in sorted(src.glob('*.json'))];assert len(allrows)==36
    cpus=sorted({v['cpu'] for v in allrows});assert len(cpus)==1
    table={};diff={}
    def pct(xs):return dict(p50=float(np.median(xs)),p95=float(np.percentile(xs,95)),max=float(np.max(xs)))
    for mode in MODES[:-1]:
        records=[s for case in allrows for s in case['rows'][mode] if s['frame']>=36]
        assert len(records)==432
        stack=[s['service_ms'] for s in records]
        table[mode]=dict(n=len(stack),service=pct(stack),wait_ms=pct([s['wait_ms'] for s in records]),
                         ack_after_release=pct([(s['ack_s']-s['release_s'])*1000 for s in records]),
                         donors_waited=sum(s['wait_ms']>1e-8 for s in records),within_period=sum(s['ack_s']-s['release_s']<=1/30 for s in records),
                         verified_private_donors=sum(s['donor'] is not None for s in records))
    for pre in ['H','HP','F8']:
        val=[r['service_ms']-b['service_ms'] for case in allrows for r,b in zip(case['rows'][pre+'_rec'][6:],case['rows'][pre+'_base'][6:],strict=True)]
        diff[pre]=pct(val)
    write(dest,dict(cpu=cpus[0],cpu_model=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),methods=table,recursive_minus_base_paired_ms=diff))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('src',type=Path);ap.add_argument('dest',type=Path);ap.add_argument('--timing',action='store_true');args=ap.parse_args()
    (timing if args.timing else summarize)(args.src,args.dest)
