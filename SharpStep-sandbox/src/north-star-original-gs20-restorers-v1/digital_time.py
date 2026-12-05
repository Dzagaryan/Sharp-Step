"""Observed whole-frame run time by method, pinned core, and preassigned optical range."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def summary(x):
    v=np.array(x,'f8')
    return dict(n=len(x),p50_ms=float(np.quantile(v,.5,method='inverted_cdf')),p95_ms=float(np.quantile(v,.95,method='inverted_cdf')),max_ms=float(v.max()),under_30Hz_count=int(np.sum(v<=1000/30)))
def main():
    owners={}
    for core,ids in {24:[51,53,55],25:[52,54,56],23:[57,59,43,45],27:[58,60,44,46],29:[41,47,49],31:[42,48,50]}.items():
        owners.update({str(i):core for i in ids})
    stats=defaultdict(lambda:defaultdict(list));base_repeat=defaultdict(list);cross=[]
    for key,core in sorted(owners.items()):
        z=read(HERE/'scores'/'fast'/(key+'.json'));base=24 if int(key)%2 else 25
        high={i for w in z['windows'] if w['high'] for i in range(w['first'],w['first']+12)}
        for group in ('fast','net'):
            cc=base if group=='fast' else core
            p=HERE/'scores'/'timings'/(group+'-'+key+'.json')
            original_net=p if group=='net' else None
            if group=='net' and cc not in (24,25):
                p=HERE/'parallel-net'/str(core)/'timings'/('net-'+key+'.json')
                parallel=HERE/'parallel-net'/str(core)/'net'/(key+'.json')
                assert parallel.read_bytes()==(HERE/'scores'/'net'/(key+'.json')).read_bytes()
                if original_net.exists():
                    cross.append(key)
            for a,values in read(p).items():
                assert len(values)==150
                for label in ('all',z['split']+'/all',z['split']+'/high','cpu-'+str(cc)):
                    chosen=[v for i,v in enumerate(values) if i in high] if label.endswith('/high') else values
                    stats[label][a].extend(chosen)
            if original_net and original_net.exists():
                for a,values in read(original_net).items():base_repeat[a].extend(values)
    result=dict(owners=owners,observed={k:{a:summary(v) for a,v in d.items()} for k,d in stats.items()},
                original_24_25={a:summary(v) for a,v in base_repeat.items()},dual_complete=sorted(cross),
                clarification='decoder-ready array to uint8 RGB after clock cutoff; actual received motor action not measured; B=1; nearest rank; timing varies with shared host')
    (HERE/'timing.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
