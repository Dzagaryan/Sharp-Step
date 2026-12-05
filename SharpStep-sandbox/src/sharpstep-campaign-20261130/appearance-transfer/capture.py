from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import json

HERE=Path(__file__).resolve().parent
prog=HERE.parent/"natural-motion/capture.py"
s=importlib.util.spec_from_file_location("planar_radiance_experiment",prog)
cam=importlib.util.module_from_spec(s);s.loader.exec_module(cam)
cam.HERE=HERE

def one(job):
    spec,source=job
    cam.SRC=HERE.parent/("causal-frame-fusion/independent" if spec["split"]=="train" else "restoration-confirm")
    return cam.one((spec,source))

if __name__=="__main__":
    data=json.loads((HERE/"design.json").read_text())
    source={s["name"]:s for s in data["sources"]}
    with ProcessPoolExecutor(4) as pool:
        for key in pool.map(one,[(v,source[v["source"]]) for v in data["assignments"]]):
            print("recorded",key,flush=True)
