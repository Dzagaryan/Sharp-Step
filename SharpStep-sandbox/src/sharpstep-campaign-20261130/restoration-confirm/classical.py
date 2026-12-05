from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import sys
import time

HERE=Path(__file__).resolve().parent
source=HERE.parent/"temporal-restoration"
sys.path.insert(0,str(source))
s=importlib.util.spec_from_file_location("classical_restoration_scores",source/"evaluate.py")
e=importlib.util.module_from_spec(s)
s.loader.exec_module(e)
e.HERE=HERE
e.SOURCE=HERE

def one(args):
    phase,spec,light=args
    while not (HERE/"images"/spec["clip_id"]/"complete.json").exists():
        time.sleep(1)
    return e.obs(args)

if __name__=="__main__":
    assert (HERE/"methods.json").exists()
    clips=e.previous.reference.read(HERE/"design.json")["clips"]
    with ProcessPoolExecutor(4) as pool:
        for key in pool.map(one,[("confirmation",s,l) for s in clips for l in (50,200,1000)]):
            print("evaluated",key,flush=True)
