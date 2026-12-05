"""Compare per-route macro EPE on one fixed anchor and identical pairwise support."""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.stats import t

def stat(values):
    x=np.array(values,dtype=float);m=float(x.mean()) if len(x) else None
    width=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else None
    return dict(n=len(x),mean=m,ci95=None if width is None else [m-width,m+width])

def aggregate(paths):
    rows={}
    for p in paths:
        v=json.loads(p.read_text());a,b=list(v['primary']['arms'])
        assert a=='S8';c=v['primary']['counts'];m=v['primary']['arms'];series=rows.setdefault(b,[])
        met={}
        for kind in ('raw','post'):
            for key in ['epe','retention','all_epe','all_retention']:
                x,y=m[a][kind][key]['window_mean'],m[b][kind][key]['window_mean']
                met[kind+'/'+key]=None if x is None or y is None else (x-y if 'epe' in key else y-x)
            for size in ('full','crop8'):
                met[kind+'/PSNR_'+size]=v['photo'][b][kind][size]['all72']-v['photo'][a][kind][size]['all72']
        series.append(dict(route=v['route'],counts=c,benefit=met))
    output={}
    for b,series in rows.items():
        output[b]=dict(per_state=series,states=len(series),source_points=sum(r['counts']['initial'] for r in series),
                       eligible_points=sum(r['counts']['sharp'] for r in series),supported_windows=sum(r['counts']['supported'] for r in series),
                       benefit={k:stat([r['benefit'][k] for r in series if r['benefit'][k] is not None]) for k in series[0]['benefit']})
    return output

if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('files',nargs='+',type=Path);arg.add_argument('--out',required=True,type=Path);args=arg.parse_args()
    args.out.write_text(json.dumps(aggregate(args.files),indent=2)+'\n')
