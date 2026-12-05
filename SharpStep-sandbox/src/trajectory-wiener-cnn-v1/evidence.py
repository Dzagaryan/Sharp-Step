"""Compact reporting with equal route/family weights and paired Student intervals."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent
def group(rows):
    names=sorted(rows[0]['metrics'])
    groups=sorted({r['route'] for r in rows})
    v={k:np.stack([np.mean([r['metrics'][k] for r in rows if r['route']==g],axis=0) for g in groups]) for k in names}
    out={'frames':len(rows),'families':len(groups),'averages':{a:x.mean(0).tolist() for a,x in v.items()},'contrasts':{}}
    for ai,a in enumerate(names):
        for b in names:
            if a==b:continue
            diff=v[a]-v[b]
            mu=diff.mean(0)
            e=t.ppf(.975,len(groups)-1)*diff.std(0,ddof=1)/np.sqrt(len(groups))
            out['contrasts'][a+' minus '+b]={'mean':mu.tolist(),'low':(mu-e).tolist(),'high':(mu+e).tolist(),'wins':(diff>0).sum(0).tolist()}
    return out
def main():
    clean=json.loads((D/'test-calibrated.json').read_text());noise=json.loads((D/'noisy-calibrated.json').read_text());sweep=json.loads((D/'transport-frames.json').read_text())
    for rows,count in [(clean,150),(noise,54),(sweep,108)]:
        assert len(rows)==count and len({(r.get('clip',r['route']),r['frame']) for r in rows})==count
    assert sum(r['early'] for r in sweep)==18
    out={k:group(rows) for k,rows in [('clean',clean),('clean_fast',[r for r in clean if r['rapid']]),('noisy',noise),('transport_full',sweep),('transport_early',[r for r in sweep if r['early']])]}
    (D/'evidence.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':main()
