from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib.util
import subprocess
import sys

HERE=Path(__file__).resolve().parent
src=HERE.parents[1]/"sharpstep-campaign-20261128/compact-confirm/acquire.py"
s=importlib.util.spec_from_file_location("native_go2_motion",src)
native=importlib.util.module_from_spec(s)
s.loader.exec_module(native)
native.HERE=HERE
native.DESIGN=HERE/"design.json"
native.CORES=("16,17","20,21","24,25")

if __name__=="__main__":
    clips=native.motions.read(native.DESIGN)["clips"]
    if len(sys.argv)>1:
        native.record(next(c for c in clips if c["clip_id"]==sys.argv[2]),int(sys.argv[3])+98800)
    else:
        subprocess.run(["sha256sum","--quiet","-c","assignment.sha256"],cwd=HERE,check=True)
        with ThreadPoolExecutor(len(native.CORES)) as pool:
            errors=sum(pool.map(native.run_lane,[(clips,i) for i in range(len(native.CORES))]),[])
        if errors:
            raise RuntimeError(errors)
