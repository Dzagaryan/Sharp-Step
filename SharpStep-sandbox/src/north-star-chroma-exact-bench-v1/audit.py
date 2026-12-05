"""Compare every archived output byte, record each frame, and preserve diagnostics on failure."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np
import fast_chroma as c

CACHE=c.HERE.parent/'north-star-continuous-stream-dev-v1'/'cache'
REFS=c.HERE.parent/'north-star-directional-luma-optics-dev-v1'/'scores'

def main(out):
    paths=sorted(CACHE.glob('acquisition-confirm-*.npz'))
    assert len(paths)==12
    rows=[];tim=time.monotonic()
    for path in paths:
        label=path.stem;old=json.loads((REFS/(label+'.json')).read_text())['frames']
        assert len(old)==102
        with np.load(path) as z:
            for ms in (2,8):
                images=z['raw'+str(ms)]
                assert images.shape==(102,216,384,3)
                for i,raw in enumerate(images):
                    known=old[i]['checks'][str(ms)]
                    assert sha256(raw).hexdigest()==known['raw']
                    pref=c.reference.filter_rgb(raw,1000,ms);pnew=c.photon.filter_rgb_exact(raw,1000,ms)
                    ref=c.reference.apply(raw,ms,'C');got=c.apply(raw,ms)
                    rh=sha256(ref).hexdigest();gh=sha256(got).hexdigest()
                    assert rh==known['C']
                    p_diff=int(np.count_nonzero(pref!=pnew));c_diff=int(np.count_nonzero(ref!=got))
                    diag=''
                    if c_diff:
                        index=tuple(int(t) for t in np.argwhere(ref!=got)[0])
                        diag=str((index,int(ref[index]),int(got[index])))
                    rows.append(dict(route=label,frame=i,exposure_ms=ms,W_diff=p_diff,C_diff=c_diff,archive_sha=rh,fast_sha=gh,first_difference=diag))
        print(label,flush=True)
    assert len(rows)==2448
    with (out/'frames.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    result=dict(states=len(paths),centers=1224,evaluated=len(rows),exposures_2=1224,exposures_8=1224,components_per_method=len(rows)*216*384*3,
                reference_and_archive_mismatch=0,photon_mismatched_images=sum(r['W_diff']>0 for r in rows),C_mismatched_images=sum(r['C_diff']>0 for r in rows),
                photon_component_differences=sum(r['W_diff'] for r in rows),C_component_differences=sum(r['C_diff'] for r in rows))
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),round(time.monotonic()-tim,1),flush=True)
    assert result['C_component_differences']==0 and result['photon_component_differences']==0

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=c.HERE);main(a.parse_args().out)
