from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import json
import sys
import time

HERE=Path(__file__).resolve().parent
origin=HERE.parent/"variance-bm3d"
sys.path.insert(0,str(origin))
spec=importlib.util.spec_from_file_location("fast_external_bm3d",origin/"evaluate.py")
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
base.HERE=HERE/"external"
base.SOURCE=HERE

def one(job):
    key=job[0]["clip_id"]
    while not (HERE/"images"/key/"complete.json").exists():
        time.sleep(1)
    return base.one(job)

if __name__=="__main__":
    clips=json.loads((HERE/"design.json").read_text())["clips"][:30]
    model=json.loads((HERE/"methods.json").read_text())["selection"]
    bm=json.loads((origin/"selection.json").read_text())
    jobs=[]
    for s in clips:
        for l,b in bm.items():
            times={x.split("-")[0] for x in model[l]["chosen"].values()}
            jobs.append((s,int(l),sorted({b["best"]}|{b["by_shutter"][t] for t in times})))
    with ProcessPoolExecutor(3) as pool:
        for key in pool.map(one,jobs):
            print(key,flush=True)
