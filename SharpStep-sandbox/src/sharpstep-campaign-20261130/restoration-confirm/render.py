from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import importlib.util

HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("raw_acquisitions",HERE.parent/"causal-frame-fusion/independent/images.py")
acq=importlib.util.module_from_spec(s)
s.loader.exec_module(acq)
acq.HERE=HERE

def one(spec):
    return acq.render(spec)

if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        for key in pool.map(one,acq.reference.read(HERE/"design.json")["clips"]):
            print("recorded",key,flush=True)
