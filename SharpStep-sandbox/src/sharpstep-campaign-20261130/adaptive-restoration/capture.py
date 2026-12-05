from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import time
import importlib.util
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("object_camera",HERE.parent/"natural-motion/capture.py")
cam=importlib.util.module_from_spec(s);s.loader.exec_module(cam)
cam.HERE=HERE;cam.SRC=HERE.parent/"fast-confirm"

def one(job):
    spec,source=job
    while not (cam.SRC/"outcomes"/(spec["motion"]+".json")).is_file():
        time.sleep(.5)
    return cam.one(job)

if __name__=="__main__":
    d=json.loads((HERE/"design.json").read_text());meta={r["name"]:r for r in d["sources"]}
    with ProcessPoolExecutor(3) as pool:
        for key in pool.map(one,[(r,meta[r["source"]]) for r in d["assignments"]]):
            print(key,flush=True)
