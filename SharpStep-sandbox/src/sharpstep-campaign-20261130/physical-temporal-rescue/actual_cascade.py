import json,sys,time
import cv2,torch,numpy as np
from register import HERE
from modules import write,ev,module
from streams import get_data,Images
from third_pass import probe
engine=module('physical_rescue_trial',HERE/'experiment.py')
third=engine.third

def run(stage,lane,lanes):
    cv2.setNumThreads(1);torch.set_num_threads(2);bank=ev.weights(841135,['task'])
    old=sorted((HERE/'results'/stage).glob('*/*.json'))
    assert len(old)=={'holdout':96,'anymal':64}[stage]
    active=[p for p in old if not json.loads(p.read_text())['raw']['ok']]
    for p in active[lane::lanes]:
        target=HERE/'timing'/stage/p.relative_to(HERE/'results'/stage)
        if target.exists():continue
        z=json.loads(p.read_text());w=get_data(z['src'],z)
        t=time.perf_counter_ns();raw=Images(w,'raw',None);s,_=probe(raw,0,len(z['ids'])-1)
        assert s is None
        end_raw=time.perf_counter_ns()
        classic=third('clahe',w,bank,raw)
        selected=classic['result'];expected=z['non_neural']['result']
        method='classic'
        if not selected['ok']:
            selected=third('network',w,bank,raw)['result'];expected=z['neural']['result'];method='neural'
        end=time.perf_counter_ns()
        assert selected['ok']==expected['ok']
        diff=None
        if selected['ok']:
            diff=float(np.max(np.abs(np.array(selected['pose'])-expected['pose'])))
            assert diff<1e-5
        write(target,dict(method=method,src=z['src'],b=z['b'],i=z['i'],ok=selected['ok'],pose_diff=diff,
                          elapsed_ms=(end-t)*1e-6,extra_ms=(end-end_raw)*1e-6,raw_ms=(end_raw-t)*1e-6))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
