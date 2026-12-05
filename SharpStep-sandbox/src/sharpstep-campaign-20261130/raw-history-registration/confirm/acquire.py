from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib.util
import subprocess,sys
D=Path(__file__).resolve().parent
p=D.parents[2]/'sharpstep-campaign-20261128/compact-confirm/acquire.py';s=importlib.util.spec_from_file_location('new_native_history',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.HERE=D;m.DESIGN=D/'design.json';m.CORES=('1','3','5')
if __name__=='__main__':
    specs=m.motions.read(m.DESIGN)['clips']
    if len(sys.argv)>1:m.record(next(c for c in specs if c['clip_id']==sys.argv[2]),int(sys.argv[3])+328164)
    else:
        with ThreadPoolExecutor(3) as pool:
            errors=sum(pool.map(m.run_lane,[(specs,i) for i in range(3)]),[])
        if errors:raise RuntimeError(errors)
