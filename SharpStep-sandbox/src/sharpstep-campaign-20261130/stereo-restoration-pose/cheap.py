"""Descriptive exclusion of the FFmpeg external filter from frozen controls."""
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
results=json.loads((here/'test-results.json').read_text())
out={}
for l,variants in results.items():
    methods=sorted(m for m in variants['own']['absolute'] if '-' in m and m.split('-')[1] not in ('motion','rgb','task','video') and 'bm3d' not in m)
    candidate=f'{12 if l=="1000" else 20}-motion';dd=[]
    for f in sorted((here/'records/test').glob('*/complete.json')):
        windows=json.loads(f.read_text())['windows'];assert len(windows)==2;means=[]
        for s in windows:
            a=json.loads((f.parent/f'{s}-{l}.json').read_text())['methods']
            def v(m):
                x=a[m]['own']
                if x['ok']:return np.minimum([15.,250.],[x['orientation_deg'],x['translation_mm']])
                return np.array([15.,250.])
            means.append([v(m)-v(candidate) for m in methods])
        dd.append(np.mean(means,axis=0))
    dd=np.array(dd);n=len(dd);weights=np.random.default_rng(916503).multinomial(n,[1/n]*n,20000)/n
    out[l]=[]
    for k in range(2):
        mean=dd[:,:,k].mean(0);i=mean.argmin();out[l].append(dict(method=methods[i],gain=float(mean[i]),ci=np.quantile((weights@dd[:,:,k]).min(1),[.025,.975]).tolist()))
(here/'cheap-results.json').write_text(json.dumps(out,indent=1)+'\n')
