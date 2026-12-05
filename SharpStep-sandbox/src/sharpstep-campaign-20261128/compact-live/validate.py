import json
import statistics
import time
import cv2
import numpy as np
from compact_model import Decoder, guide, torch, HERE
from scorer import Scorer, causal_fields
from photon_filter import filter_rgb
torch.set_num_threads(2)
cv2.setNumThreads(1)
net=Scorer(threads=2)
nets={k:Decoder(k) for k in ('RGB','Gyro')}
rng=np.random.default_rng(2403781)
costs={k:[] for k in ('guide','RGB','Gyro')}
t=np.arange(0,2.005,.005)
for i in range(36):
    c=(i+.5)/30
    available=t<=c+.010+1.e-10
    # A regularly spaced future sentinel cannot enter either field.
    imu=rng.normal(0,2.0,size=(len(t),3)).astype('f4')
    imu[~available] = 120.0
    g,n=causal_fields(t,imu,[c])
    start=time.perf_counter_ns()
    actual=guide(t[available],imu[available],c)
    costs['guide'].append((time.perf_counter_ns()-start)/1e6)
    np.testing.assert_array_equal(g[0],actual)
    assert n[0]==available.sum()
    raw=rng.integers(8,246,(216,384,3),dtype='u1')
    base=filter_rgb(raw,1000,20)
    ref=net.predict(raw,g[0],('candidate','rgb'))
    for mode,key in [('RGB','rgb'),('Gyro','candidate')]:
        start=time.perf_counter_ns()
        out=nets[mode].apply(raw,base,g[0])
        costs[mode].append((time.perf_counter_ns()-start)/1e6)
        np.testing.assert_array_equal(out,ref[key])
(HERE/'validation.json').write_text(json.dumps(dict(synthetic_frames=36,guide_byte_exact=36,decoder_byte_exact=72,
         p50_ms={k:statistics.median(v[2:]) for k,v in costs.items()},
         p95_ms={k:float(np.quantile(v[2:],.95)) for k,v in costs.items()}),indent=2)+'\n')
