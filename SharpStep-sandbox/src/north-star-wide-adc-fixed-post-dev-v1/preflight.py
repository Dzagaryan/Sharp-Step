from pathlib import Path
import sys,json,os,time
import numpy as np
R=Path(__file__).resolve().parent;RUNS=R.parent
sys.path[:0]=[str(RUNS/'north-star-readout-bench-v1'),str(RUNS/'north-star-wall-clock-v1'),str(RUNS/'../control_gs')]
from tile_noise import bind_pool
from fast_post import restore
from photon_restore import filter_rgb
from optimized import filter_rgb_exact
import cv2
cv2.setNumThreads(1)
def run():
    times=[];bad=[];n=0
    with bind_pool([16,17,18,19,20,21]) as worker:
        for rid in ('anticipate-01','anticipate-04'):
            for arm in ('S0','C0'):
                p=RUNS/'north-star-wide-adc-phase-live-dev-v1/cases'/f'{rid}-red-{arm}'
                with np.load(p/'vision/frames.npz') as z:raw=z['raw'];enh=z['enhanced']
                rows=json.loads((p/'events.json').read_text())['frames']
                for i,(x,expected,f) in enumerate(zip(raw,enh,rows,strict=True)):
                    white=f['white'];ms=f['exposure_ms']
                    a=time.monotonic();ref=filter_rgb_exact(x,white*8/ms,ms);b=time.monotonic();opt=restore(x,white,ms,worker);c=time.monotonic()
                    assert np.array_equal(expected,ref) and np.array_equal(filter_rgb(x,white*8/ms,ms),ref)
                    if not np.array_equal(opt,ref):bad.append([rid,arm,i])
                    times.append([1000*(b-a),1000*(c-b)]);n+=1
    assert n==288
    out={'images':n,'checked_components':n*216*384*3,'mismatched':bad,'qualified':not bad,'uncontrolled_descriptive_median_ms':np.median(times,axis=0).tolist()}
    (R/'preflight.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':run()
