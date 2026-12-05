from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import importlib.util,sys
HERE=Path(__file__).resolve().parent
src=HERE.parents[3]/'sharpstep-campaign-20261128/compact-confirm/acquire.py'
spec=importlib.util.spec_from_file_location('frozen_native_aqo',src)
acq=importlib.util.module_from_spec(spec);spec.loader.exec_module(acq)
acq.HERE=HERE;acq.DESIGN=HERE/'design.json';acq.CORES=('2','4','6','7')
if __name__=='__main__':
    assigned=acq.motions.read(acq.DESIGN)['clips']
    if len(sys.argv)>1:acq.record(next(s for s in assigned if s['clip_id']==sys.argv[2]),int(sys.argv[3])+16030)
    else:
        with ThreadPoolExecutor(4) as pool:
            errors=sum(pool.map(acq.run_lane,[(assigned,i) for i in range(4)]),[])
        if errors:raise RuntimeError(errors)
