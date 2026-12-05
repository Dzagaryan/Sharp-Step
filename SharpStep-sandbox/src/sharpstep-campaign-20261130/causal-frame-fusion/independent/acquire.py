"""Acquire one native trajectory per assigned ID and retain deterministic reset prefixes."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import sys

HERE = Path(__file__).resolve().parent
src = HERE.parents[2]/"sharpstep-campaign-20261128/compact-confirm/acquire.py"
mod = importlib.util.spec_from_file_location("frozen_native_acquisition", src)
acq = importlib.util.module_from_spec(mod)
mod.loader.exec_module(acq)
acq.HERE = HERE
acq.DESIGN = HERE/"design.json"
acq.CORES = ("0,1", "4,5", "8,9", "16,17", "20,21", "22,23")
if __name__=="__main__":
    specs = acq.motions.read(acq.DESIGN)["clips"]
    if len(sys.argv)>1:
        acq.record(next(s for s in specs if s["clip_id"]==sys.argv[2]), int(sys.argv[3])+9030)
    else:
        with ThreadPoolExecutor(len(acq.CORES)) as pool:
            errors = sum(pool.map(acq.run_lane, [(specs, i) for i in range(len(acq.CORES))]), [])
        if errors:
            raise RuntimeError(errors)
