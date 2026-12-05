"""Paired route contrasts using per-frame median repeat and empirical route p95."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
rows=list(csv.DictReader((HERE/'times.csv').open()))
assert len(rows)==704
def interval(data):
    m=float(np.mean(data));width=float(t.ppf(.975,len(data)-1)*np.std(data,ddof=1)/np.sqrt(len(data)))
    return [m,m-width,m+width]
out={}
for clock in ('native','recorded_guard'):
    for arm in ('A','B-fast'):
        for metric in ('tail_ms','cpu_ms'):
            by={}
            for case in ('rates01','rates02','rates03','rates04'):
                vals={}
                for method in ('partial','row'):
                    r=[a for a in rows if (a['route'],a['clock'],a['arm'],a['method'])==(case,clock,arm,method)]
                    sample=[np.median([float(x[metric]) for x in r if x['id']==key]) for key in sorted({x['id'] for x in r})]
                    assert len(r)==22 and len(sample)==11
                    vals[method]=float(np.quantile(sample,.95,method='inverted_cdf'))
                by[case]=vals
            out[clock+'/'+arm+'/'+metric]=dict(routes=by,row=np.mean([v['row'] for v in by.values()]),
                   partial=np.mean([v['partial'] for v in by.values()]),row_minus_partial=interval([v['row']-v['partial'] for v in by.values()]))
(HERE/'results.json').write_text(json.dumps(out,indent=1)+'\n')
print([(k,[round(x,3) for x in v['row_minus_partial']]) for k,v in out.items()])
