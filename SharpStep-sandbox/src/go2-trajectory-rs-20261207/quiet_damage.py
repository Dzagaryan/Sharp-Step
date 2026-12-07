import csv
from collections import defaultdict
import numpy as np
from camera import ROOT,GROUPS
from aggregate import write
def main():
    meta=np.genfromtxt(ROOT/'arrays_causal/test/ids.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
    v=meta['lead']==8
    with np.load(ROOT/'scores/test/roster.npz') as z:quiet=z['masks'][v,GROUPS.index('quiet')]
    selected=set(zip(meta['route'][v][quiet],meta['center'][v][quiet]));res=defaultdict(list)
    for p in (ROOT/'rectification/test').glob('*.csv'):
        with p.open() as f:
            for r in csv.DictReader(f):
                if (r['route'],int(r['center'])) in selected:res[r['method'],r['path'],r['depth']].append((float(r['raw']),float(r['error'])))
    out=[]
    for (name,path,depth),data in res.items():
        raw,err=np.array(data).T;bad=err>raw;low=raw<=.10
        out.append(dict(name=name,path=path,depth=depth,n=len(raw),worse_pct=100*bad.mean(),small_n=low.sum(),cross_pct=100*(err[low]>.10).mean(),added=np.mean(err[bad]-raw[bad]) if bad.any() else 0))
    write('quiet-damage.csv',out)
if __name__=='__main__':main()
