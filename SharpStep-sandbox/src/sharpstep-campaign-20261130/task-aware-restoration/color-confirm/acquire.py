from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
old=here.parents[2]/'sharpstep-campaign-20261128'
src=old/'compact-confirm/acquire.py'
loader=importlib.util.spec_from_file_location('color_native_adapter',src)
native=importlib.util.module_from_spec(loader);loader.loader.exec_module(native)
native.HERE=here;native.DESIGN=here/'design.json';native.CORES=('10','12','14')
if __name__=='__main__':
    clips=native.motions.read(native.DESIGN)['clips']
    if sys.argv[1]=='one':
        spec={c['clip_id']:c for c in clips}[sys.argv[2]]
        native.record(spec,110+int(sys.argv[3]))
    else:
        assert sys.argv[1]=='all' and len(clips)==45
        with ThreadPoolExecutor(3) as pool:bad=sum(pool.map(native.run_lane,[(clips,j) for j in range(3)]),[])
        if bad:raise RuntimeError(bad)
