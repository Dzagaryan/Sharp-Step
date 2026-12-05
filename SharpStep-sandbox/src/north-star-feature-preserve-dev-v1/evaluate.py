"""Leave an entire physical route out of selecting one operator for both exposures."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

ROOT = Path(__file__).resolve().parent
METRICS = ('epe','retention','full','crop')
CANDIDATES = ('W5','W3','Corner')


def average(values):
    observed = [v for v in values if v is not None]
    return mean(observed) if observed else None


def marginal(rows):
    return {col:average([r[col] for r in rows]) for col in METRICS}


def contrast(a,b):
    return {col:(a[col]-b[col]) * (-1 if col=='epe' else 1) if a[col] is not None and b[col] is not None else None
            for col in METRICS}


def admissible(d):
    return d['full'] >= -.1 and d['crop'] >= -.1 and d['retention'] >= -.03


def choose(people):
    scores={m:marginal([p[m] for p in people]) for m in CANDIDATES}
    candidates=[m for m in CANDIDATES if admissible(contrast(scores[m], scores['W5']))]
    return min(candidates,key=lambda m:scores[m]['epe'])


def interval(values):
    x=[v for v in values if v is not None]
    n=len(x)
    avg=mean(x)
    rad=t.ppf(.975,n-1) * stdev(x)/n**.5 if n>1 else None
    return dict(n=n,mean=avg,ci95=[avg-rad,avg+rad] if rad is not None else None)


def main():
    paths={}
    casts={**{k:float for k in METRICS}, **{k:int for k in ('ms','detected','geometric','eligible')}}
    for raw in csv.DictReader((ROOT/'per-route-exposure.csv').open()):
        r = {k: (casts[k](v) if v else None) if k in casts else v for k,v in raw.items()}
        route=r['route']
        paths.setdefault(route,{2:{},8:{}})[r['ms']][r['method']]=r
    assert len(paths)==40
    combined={name:{m:marginal([v[m] for v in scenes.values()]) for m in ('raw',*CANDIDATES)}
              for name,scenes in paths.items()}
    decisions={key:choose([v for other,v in combined.items() if other!=key]) for key in combined}
    combined_selection=choose(list(combined.values()))
    strata={'GS2':{k:v[2] for k,v in paths.items()},'GS8':{k:v[8] for k,v in paths.items()},'equal_exposure':combined}
    result={}
    for label,routes in strata.items():
        rows=[]
        for key,v in routes.items():
            choices={m:v[m] for m in ('raw',*CANDIDATES)}
            choices['LOO']=v[decisions[key]]
            rows.append(choices)
        all_signatures={m:marginal([c[m] for c in rows]) for m in rows[0]}
        paired={}
        for method in (*CANDIDATES,'LOO'):
            paired[method]={}
            for comp in ('raw','W5'):
                delta=[contrast(x[method],x[comp]) for x in rows]
                paired[method][comp]={metric:interval([v[metric] for v in delta]) for metric in METRICS}
        result[label]=dict(methods=all_signatures,paired=paired)
    eligible=[v[2]['W5']['eligible'] for v in paths.values()]
    gate=result['equal_exposure']['paired']['LOO']
    pass_epe=all(gate[comp]['epe']['mean']>=.020 for comp in ('raw','W5'))
    pass_protect=admissible({metric:v['mean'] for metric,v in gate['W5'].items()})
    with (ROOT/'held-out-choice.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(('held_out_route','selected_filter','fit_routes','held_out_epe_supported'))
        for k,v in decisions.items():
            out.writerow((k,v,len(paths)-1,int(paths[k][2]['W5']['eligible']>0)))
    data=dict(routes=len(paths),epe_supported=sum(x>0 for x in eligible),features=sum(eligible),
              frames_per_exposure=len(paths)*12,counts=dict(Counter(decisions.values())),
              all_train_choice=combined_selection,advance=bool(pass_epe and pass_protect),strata=result)
    (ROOT/'summary.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
