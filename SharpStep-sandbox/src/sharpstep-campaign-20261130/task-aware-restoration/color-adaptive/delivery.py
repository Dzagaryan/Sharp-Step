import json,os,time
from pathlib import Path
import cv2
import numpy as np
from portable.camera import correct_frame,measured_context
from portable import filter_rgb,restore_rgb
HERE=Path(__file__).resolve().parent
def clock():
    os.sched_setaffinity(0,{14});cv2.setNumThreads(1);images=[]
    for k in range(41,51):
        with np.load(HERE.parent/'landmark-policy/images'/f'{k}-98.npz') as q:images.extend(q['noisy'][::2])
    budgets=(625,2500,10000);rng=np.random.default_rng(391172);report={}
    for b in budgets:
        orders=[(kind,j) for j in rng.permutation(len(images)) for kind in rng.permutation(['local','budget'])]
        for x in images[:6]:
            for use in (True,False):correct_frame(x,b,use_local_details=use)
        times={k:[] for k in ('local','budget')};changed={k:0 for k in times}
        for kind,j in orders:
            x=images[j];use=kind=='local';t=time.perf_counter_ns();a=correct_frame(x,b,use_local_details=use);el=(time.perf_counter_ns()-t)/1e6
            p=filter_rgb(x,b*8/20,20);times[kind].append(el);changed[kind]+=int(np.any(p!=a))
            np.testing.assert_array_equal(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),cv2.cvtColor(p,cv2.COLOR_RGB2GRAY))
            if use:np.testing.assert_array_equal(a,restore_rgb(x,b*8/20,20))
            if b>=10000:np.testing.assert_array_equal(a,p)
        report[b]={k:dict(p50=float(np.median(v)),p95=float(np.quantile(v,.95)),n=len(v),changed=changed[k]) for k,v in times.items()}
        assert measured_context(b)['sampled_interval']==[b,b]
    assert measured_context(2000)['sampled_interval']==[1250,2500]
    assert measured_context(100000)['sampled_interval']==[20000,None]
    (HERE/'delivery.json').write_text(json.dumps(report,indent=1)+'\n')
    print(report)
if __name__=='__main__':clock()
