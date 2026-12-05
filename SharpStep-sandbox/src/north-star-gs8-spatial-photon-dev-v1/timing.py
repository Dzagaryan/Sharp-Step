import argparse,json,os
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns
import numpy as np,cv2
from spatial import HERE,RUNS,model,photon
def main(root):
    with np.load(HERE/'weights.npz') as z:coef=z['coef'];strength=float(z['strength'])
    records=[];design=json.loads((RUNS/'north-star-light-switch-live-v1/design.json').read_text())
    for n,f in enumerate(sorted((root/'candidate-scores').glob('*.json'))):
        d=json.loads(f.read_text());row=d['row'];case=RUNS/'north-star-light-switch-live-v1/cases'/'-'.join(row)
        checks=json.loads((RUNS/'north-star-variable-light-command-optics-v1/scores'/f.name).read_text())['exposure_hashes']
        with np.load(case/'vision/camera.npz') as z:raw=z['raw_rgb']
        for i,im in enumerate(raw):
            order=['spatial','Photon'] if (n+i)%2 else ['Photon','spatial'];ms={}
            for k in order:
                start=perf_counter_ns()
                v=model(im,coef,strength) if k=='spatial' else photon(im)[0]
                ms[k]=(perf_counter_ns()-start)/1e6
                assert sha256(v).hexdigest()==(d['sha'][i] if k=='spatial' else checks[i][0][2])
            pure='mixed' if i==d['mixed'] else ('dark' if (i>d['mixed'])==(d['light_after']==50) else 'bright')
            records.append(dict(path='-'.join(row),frame=i,light=pure,ms=ms))
    assert len(records)==816
    def quant(x):return np.quantile(x,[.5,.95],method='inverted_cdf').tolist()
    def stats(rec):
        x=[o['ms'] for o in rec]
        return dict(n=len(x),Photon=quant([v['Photon'] for v in x]),spatial=quant([v['spatial'] for v in x]),paired_add=quant([v['spatial']-v['Photon'] for v in x]))
    result=dict(affinity=sorted(os.sched_getaffinity(0)),opencv_threads=cv2.getNumThreads(),all=stats(records),dark=stats([x for x in records if x['light']=='dark']),bright=stats([x for x in records if x['light']=='bright']),records=records)
    (root/'timing.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE);a=p.parse_args();main(a.out)
