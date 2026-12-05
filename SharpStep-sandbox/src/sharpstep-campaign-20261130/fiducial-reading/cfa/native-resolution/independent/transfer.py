"""Descriptive effect of the small development sample on threshold-window ranking."""
import sys,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
from paths import read,write
from metrics import evaluate

def measure(loc,truth,data):
    r=read(data)['records'];out={}
    kept={'ordinary-1.5-9','ordinary-1.5-5','ordinary-2-9'}
    for l in [200,1000]:
        table={}
        for m in sorted(kept):
            cells={}
            for rec in r:
                if rec['mode']!=m or rec['light']!=l:continue
                g=read(truth/rec['clip']/'truth.json');pr=[e['outputs'] if e['timely'] else [] for e in rec['events']]
                _,_,obs=evaluate(g,pr)
                for labels,o in zip(g,obs):
                    for tag in labels:
                        if not tag['eligible'] or tag['side_px']>=35:continue
                        band="low" if tag["contrast"]<.35 else "middle" if tag["contrast"]<.6 else "high"
                        key=f"{int(tag['side'])}/{band}"
                        a=cells.setdefault(key,[0,0]);a[0]+=1;a[1]+=tag['id'] in o['useful']
            table[m]=cells
        out[l]=table
    return out
def main():
    rd=HERE.parent
    s1=read(rd/'scale-session.json')['session'];s2=read(HERE/'completed.json')['session']
    tables={'dev':measure('dev',rd.parent/'captures/dev',rd/'receipts/scale'/(s1+'-events.json')),
            'fresh':measure('fresh',HERE/'images',HERE/'receipts'/(s2+'-events.json'))}
    summary={};m='ordinary-1.5-5';b='ordinary-1.5-9'
    for l in [200,1000]:
        d=tables['dev'][l];f=tables['fresh'][l];shared=sorted(set(d[m])&set(f[m]))
        q={}
        for target in ['dev','fresh']:
            w=np.array([tables[target][l][m][k][0] for k in shared]);den_total=sum(v[0] for v in tables[target][l][m].values())
            v={}
            for source,t in [('dev',d),('fresh',f)]:
                delta=np.array([(t[m][k][1]-t[b][k][1])/t[m][k][0] for k in shared]);v[source]=float(np.average(delta,weights=w))
            q[target]=dict(n_common=int(w.sum()),n_total=den_total,standardized_delta=v)
        summary[l]=dict(shared=shared,standardized=q)
    write(HERE/'transfer-diagnostic.json',dict(tables=tables,summary=summary))
if __name__=='__main__':main()
