"""Audit the negative margin of the recent unavailable frame as well as the chosen pair."""
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
def read(p):return json.loads(p.read_text())
def summarize(v):
    return dict(n=len(v),ready=sum(x>=0 for x in v),min=min(v),median=float(np.median(v)),max=max(v))
def main():
    rows=[]
    for folder in sorted((RUNS/'north-star-preview-confirm-v1'/'cases').glob('confirm-*')):
        d=read(folder/'vision/photon-stages.json'); cut=d['preparation']['36']['wall_prepare_start']
        rows.append(dict(case=folder.name,cohort='confirm',arm='F8',clock='raw-ready in optical worker',
            f34_ms=1000*(cut-d['frames'][34]['wall_noisy_ready']),f35_ms=1000*(cut-d['frames'][35]['wall_noisy_ready'])))
    for arm in ('F8','S','C'):
        for folder in sorted((RUNS/'north-star-window-live-v1'/'cases').glob('window-*-'+arm+'-stop')):
            d=read(folder/'vision/camera.json');cut=d['preparations']['36']['host_prepare_s']
            rows.append(dict(case=folder.name,cohort='wall',arm=arm,clock='public raw+enhanced packet',
                f34_ms=1000*(cut-d['frames'][34]['publish_after_wall_s']),f35_ms=1000*(cut-d['frames'][35]['publish_after_wall_s'])))
    assert len(rows)==63
    stats={}
    for c,a in sorted({(r['cohort'],r['arm']) for r in rows}):
        sel=[r for r in rows if r['cohort']==c and r['arm']==a]
        stats[c+'_'+a]={k:summarize([r[k] for r in sel]) for k in ('f34_ms','f35_ms')}
    (HERE/'readiness.json').write_text(json.dumps(dict(rows=rows,groups=stats),indent=2)+'\n')
if __name__=='__main__':main()
