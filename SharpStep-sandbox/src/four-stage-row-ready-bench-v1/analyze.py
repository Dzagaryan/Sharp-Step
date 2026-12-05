"""Route-paired critical path and aggregate CPU statistics of exact RAW replay."""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
METRICS={"tail_p95_ms":("real_wall_after_row_ms",95),"release_p95_ms":("real_wall_after_final_release_ms",95),
         "cpu_p95_ms":("total_cpu_ms",95),"cpu_mean_ms":("total_cpu_ms",None),"gates_p95_ms":("row_to_final_release_ms",95),
         "adc_tiles_by_close":("adc_done_by_close",None),"render_tiles_by_close":("render_done_by_close",None),
         "pre_to_raw_p95_ms":("prep_to_raw_ms",95),"rng_mean_ms":("noise_wall_ms",None)}

def interval(x):
    a=np.asarray(x,float);avg=float(a.mean());d=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return dict(mean=avg,lo=float(avg-d),hi=float(avg+d),routes=len(a))


def one(mode):
    routes={}
    sums=[]
    for arm in ('A','B-fast'):
        route_data={}
        for i in range(1,5):
            route=f'rates{i:02d}';rows=json.loads((HERE/mode/f'{route}-{arm}.json').read_text())
            assert len(rows)==99
            by={}
            for row in rows:
                key=row['frame']
                by.setdefault(key,set()).add(tuple(row[k] for k in ('raw_sha','linear_sha','adc_sha')))
            assert len(by)==11 and all(len(x)==1 for x in by.values())
            assert not any(x['fallback'] for x in rows)
            stats={}
            for scheduler in ('legacy','barrier','row_ready'):
                filtered=[x for x in rows if x['method']==scheduler]
                stats[scheduler]={}
                for name,(field,quantile) in METRICS.items():
                    v=np.asarray([r[field] for r in filtered])
                    stats[scheduler][name]=float(v.mean() if quantile is None else np.percentile(v,quantile))
            route_data[route]=stats
        summary={key:{m:interval([a[key][m] for a in route_data.values()]) for m in METRICS} for key in ('legacy','barrier','row_ready')}
        for ref in ('legacy','barrier'):
            delta={k:interval([r[ref][k]-r['row_ready'][k] for r in route_data.values()]) for k in METRICS}
            summary[ref+'_minus_row_ready']=delta
            sums.append(dict(clock=mode,arm=arm,from_scheduler=ref,
                             **{k+'_'+st:iv[st] for k,iv in delta.items() for st in ('mean','lo','hi')}))
        routes[arm]=dict(routes=route_data,summary=summary)
    return routes,sums

if __name__=='__main__':
    result={}; rows=[]
    for mode in ('native','recorded_guard'):
        if len(list((HERE/mode).glob('*.json')))!=8:continue
        result[mode],samples=one(mode);rows.extend(samples)
    if rows:
        with (HERE/'contrasts.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
        for mode,data in result.items():
            for arm,entry in data.items():
                s=entry['summary']
                print(mode,arm)
                for k,v in s.items():
                    print(k,*[round(v[m]['mean'],3) for m in ('tail_p95_ms','release_p95_ms','cpu_mean_ms','adc_tiles_by_close')],
                          [round(v['tail_p95_ms'][q],3) for q in ('lo','hi')])
