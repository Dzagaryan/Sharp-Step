"""One dedicated core, same acquired frame, interleaved matched raw→RGB completion."""
from argparse import ArgumentParser
import os,time
from pathlib import Path
import cv2,numpy as np
from operators import HERE,RUNS,current,Fast,load
import json,hashlib
cv2.setNumThreads(1)
read=lambda f:json.loads(f.read_text())
def main(out):
    rec=[];live=RUNS/'north-star-light-switch-live-v1'
    for p in sorted((out/'scores').glob('*.json')):
        d=read(p);row=d['row'];case=live/'cases'/'-'.join(row)
        with np.load(case/'vision/camera.npz') as z:raw=z['raw_rgb']
        fast=Fast()
        for i,im in enumerate(raw):
            cost={};dark=(d['light_after']==50) if i>d['mixed'] else (d['light_after']==5000)
            names=['Photon','FAST'] if (i+int(row[0][-2:]))%2==0 else ['FAST','Photon']
            for m in names:
                t=time.perf_counter_ns();v=fast(im) if m=='FAST' else current(im)[0]
                cost[m]=(time.perf_counter_ns()-t)*1e-6
                assert hashlib.sha256(v).hexdigest()==d['sha'][m][i]
            rec.append(dict(row=row,i=i,dark=dark,mixed=i==d['mixed'],cost=cost))
    def stat(rr):
        x=np.array([[s['cost'][m] for m in ('Photon','FAST')] for s in rr]);v=x[:,1]-x[:,0]
        return dict(n=len(x),Photon_p50_p95=np.quantile(x[:,0],[.50,.95],method='inverted_cdf').tolist(),FAST_p50_p95=np.quantile(x[:,1],[.50,.95],method='inverted_cdf').tolist(),paired_add_p50_p95=np.quantile(v,[.5,.95],method='inverted_cdf').tolist())
    d=dict(affinity=sorted(os.sched_getaffinity(0)),threads=cv2.getNumThreads(),all=stat(rec),dark=stat([v for v in rec if v['dark'] and not v['mixed']]),bright=stat([v for v in rec if not v['dark'] and not v['mixed']]),cases=rec)
    assert len(rec)==816;(out/'timing'/'matched.json').write_text(json.dumps(d,separators=(',',':'))+'\n')
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--out',type=Path,default=HERE);args=p.parse_args();main(args.out)
