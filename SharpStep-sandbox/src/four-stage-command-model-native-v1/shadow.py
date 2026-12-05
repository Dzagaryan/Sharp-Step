"""Batch-from-poses research oracle to audit every actual exposure, ADC14, RAW, warp and POST."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import cv2
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'four-stage-row-ready-bench-v1'),str(H.parent/'four-stage-rates-live-v1')]
import bench
from live_camera import restore
bench.LIVE=H;bench.D=json.loads((H/'design.json').read_text())

def one(route,arm):
    case=H/'cases'/f'{route}-{arm}'
    rec=bench.Recording(route,arm);pool=bench.optics.bind_pool([29,30,31])
    with np.load(case/'vision'/'frames.npz') as v:post=v['enhanced']
    warped=np.load(case/'vision'/'warp.npy',mmap_mode='r')
    rows=[]
    for k in range(72):
        f=bench.Frame(rec,k,pool,'legacy','native')
        f.rngdata=rec.noise.read(k,f.ms)[0]
        at=round(rec.ev[k]['closed_native_s']*200)
        f.populate(0,0,bench.H,at)
        def piece(n):f.render(n);f.consume(n)
        for fut in [pool.submit(piece,n) for n in range(6)]:fut.result()
        raw,white=bench.display(f.adc)
        assert bench.digest(f.linear)==rec.ev[k]['linear_sha']
        assert white==rec.ev[k]['white']
        np.testing.assert_array_equal(f.adc,rec.adc[k]);np.testing.assert_array_equal(raw,rec.raw[k])
        w,rgb=restore(raw,np.array(rec.ev[k]['post_twist']),rec.view.lens,f.ms,white,.012)
        np.testing.assert_array_equal(w,warped[k]);np.testing.assert_array_equal(rgb,post[k])
        rows.append(dict(frame=k,radiance=rec.ev[k]['linear_sha'],adc=bench.digest(f.adc),raw=bench.digest(raw),
                         warp=bench.digest(w),post=bench.digest(rgb)))
    rec.noise.close();pool.shutdown()
    return dict(verified=len(rows),bytes_per_full_rgb=216*384*3,frames=rows)

def main():
    os.sched_setaffinity(0,{28});cv2.setNumThreads(1)
    out={}
    for route,arm in bench.D['assignments']:
        out[route+'-'+arm]=one(route,arm);print(route,arm,flush=True)
    (H/'shadow.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    if len(sys.argv)>1:
        H=Path(sys.argv[1]).resolve();bench.LIVE=H;bench.D=json.loads((H/'design.json').read_text())
    main()
