from pathlib import Path
import argparse,os,hashlib
import numpy as np,cv2
from run_corpus import D,P,rd,wr,estimate
def run(out,cpu):
    os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1);rec=[]
    for item in rd(P/'manifest.json')['clips']:
        if item['split']!='test':continue
        m=rd(D/'canonical'/'scores'/(item['clip_id']+'.json'))
        with np.load(P/item['frames']) as frames:g=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in frames['blur_20ms']]
        for idx,w in enumerate(m['windows']):
            if w['eligible']==0:continue
            j=w['first'];query=np.array(w['xy0'],dtype='f4')
            for met in (['LK','affine'] if idx%2 else ['affine','LK']):
                x,v,la,tt=estimate(g[j:j+12],query,met=='affine')
                assert hashlib.sha256(x.tobytes()+v.tobytes()+la.tobytes()).hexdigest()==w['streams']['raw'][met]['track_hash']
                rec.append(dict(clip=item['clip_id'],first=j,n=w['eligible'],method=met,init=tt[0],ms=tt[1:]))
    summ={}
    for met in ('LK','affine'):
        tm=[v for r in rec if r['method']==met for v in r['ms']];ns=[r['n'] for r in rec if r['method']==met];summ[met]=dict(n=len(tm),requests_range=[min(ns),max(ns)],p95=float(np.percentile(tm,95)),p50=float(np.median(tm)))
    wr(out,dict(summary=summ,records=rec,cpu=cpu))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--cpu',type=int,default=23);u=a.parse_args();run(u.out,u.cpu)
