"""Joint capacity and command magnitude diagnostics from the exact received bytes."""
import json,sys
from collections import defaultdict
import numpy as np
from common import HERE,meta,yaw,write
from summarize import quant

def main():
    modes=defaultdict(list)
    for p in sorted((HERE/'runs').glob('*/labels.json')):
        f=json.loads((p.parent/'frontend.json').read_text())
        ref=json.loads(p.read_text());m=meta(f['tag'])
        packets=json.loads((p.parent/'received.json').read_text())
        best={}
        for r in packets:
            if r[6]<=0 and ((r[0],r[1]) not in best or best[r[0],r[1]][2]<r[2]):
                best[r[0],r[1]]=r
        arms={}
        for arm in range(3):
            rows=[r for (i,k),r in best.items() if k==arm]
            out={}
            for k in ['direct','lidar']:
                geo=[(r,ref[f'{r[4]}/{r[0]}'][k]) for r in rows if k in ref[f'{r[4]}/{r[0]}']]
                gs=[(r,float(yaw(q,m['K'],m['D'])[0])) for r,q in geo]
                directional=[(r,w) for r,w in gs if abs(w)>=.01]
                out[k]=dict(n=len(gs),meaningful=len(directional),
                            sign_correct=sum(r[-1]*w>0 for r,w in directional),
                            gt_yaw=[abs(w) for _,w in gs],errors_yaw=[abs(r[-1]-w) for r,w in gs])
            arms[arm]=out
        a=f['frames'];lag=np.array([x[9] for x in a]);clock=np.array([x[1] for x in a])
        slope=np.polyfit(clock-clock[0],lag,1)[0] if len(a)>1 else None
        modes[f['mode']].append(dict(name=p.parent.name,per_arm=arms,duration=float(clock[-1]-clock[0]),
                                  rate=(len(a)-1)/(clock[-1]-clock[0]),slope_ms_s=float(slope),
                                  first_median=float(np.median(lag[:5])),last_median=float(np.median(lag[-5:]))))
    out={}
    for mode,routes in modes.items():
        o=dict(chunks=len(routes),slope_ms_per_s=quant([x['slope_ms_s'] for x in routes]),
               source_hz=quant([x['rate'] for x in routes]),by_chunk=[{k:v for k,v in x.items() if k!='per_arm'} for x in routes],
               arms={})
        for a,name in enumerate(('hold','visual','gyro')):
            o['arms'][name]={}
            for label in ('direct','lidar'):
                g=[x['per_arm'][a][label] for x in routes]
                o['arms'][name][label]=dict(n=sum(z['n'] for z in g),meaningful=sum(z['meaningful'] for z in g),
                   sign=sum(z['sign_correct'] for z in g),gt_abs_yaw=quant(sum((z['gt_yaw'] for z in g),[])),
                   abs_yaw_error=quant(sum((z['errors_yaw'] for z in g),[])))
        out[mode]=o
    write(HERE/'capacity.json',out)

if __name__=='__main__':main()
