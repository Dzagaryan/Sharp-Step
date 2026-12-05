from pathlib import Path
import importlib.util
from concurrent.futures import ThreadPoolExecutor
import sys
here=Path(__file__).resolve().parent
source=here.parents[2]/'sharpstep-campaign-20261128/compact-confirm/acquire.py'
s=importlib.util.spec_from_file_location('original_acquisition',source);n=importlib.util.module_from_spec(s);s.loader.exec_module(n)
n.HERE=here;n.DESIGN=here/'design.json';n.CORES=('0','8','16','20','22')
if __name__=='__main__':
    specs=n.motions.read(n.DESIGN)['clips']
    if len(sys.argv)>1:
        n.record(next(v for v in specs if v['clip_id']==sys.argv[2]),1000+int(sys.argv[3]))
    else:
        with ThreadPoolExecutor(5) as p:errors=sum(p.map(n.run_lane,[(specs,i) for i in range(5)]),[])
        assert not errors,errors
