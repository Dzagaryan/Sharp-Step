from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import importlib.util
import json
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"causal-frame-fusion/independent"
sys.path.insert(0,str(SOURCE))
spec=importlib.util.spec_from_file_location("paired_exposure_scorer",SOURCE/"score.py")
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
from filters import build


def obs(job):
    phase,spec,light=job
    key=spec["clip_id"]
    dest=HERE/"development"/phase/key/(str(light)+".json")
    if dest.is_file():
        return key
    dest.parent.mkdir(parents=True,exist_ok=True)
    src=SOURCE/"images"/key
    windows=previous.reference.read(src/"complete.json")["windows"]
    rows={}
    for start in windows:
        with np.load(src/f"{start}.npz") as z:
            truth=z["truth"];n=int(z["n_all"]);sharp=z["sharp"][1:]
            methods={}
            for ms in previous.optics.DURATIONS:
                photos=[previous.optics.filter_rgb_exact(v,light,ms) for v in z[f"raw_{light}_{ms}"][-12:]]
                methods_={"single":photos,**build(photos,light*ms/8)}
                for m,seq in methods_.items():
                    gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in seq]
                    color=[previous.restore_color(v) for v in seq]
                    # The delivered color version preserves these exact tracking inputs.
                    for g,c in zip(gray,color):
                        np.testing.assert_array_equal(g,cv2.cvtColor(c,cv2.COLOR_RGB2GRAY))
                    methods[f"{ms}-{m}"]=dict(rgb=previous.metric(color,sharp),plain=previous.metric(seq,sharp),
                                               tracks=previous.measure_trajectories(gray,truth,n))
            rows[str(start)]=methods
    temp=dest.with_suffix(".tmp")
    previous.reference.write_json(temp,dict(id=key,light=light,windows=rows))
    temp.replace(dest)
    return key


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["train","val"])
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    clips=json.loads((SOURCE/"design.json").read_text())["clips"]
    selected=clips[:30] if a.phase=="train" else clips[30:]
    if a.phase=="val":
        assert (HERE/"selection.json").exists()
    with ProcessPoolExecutor(a.workers) as pool:
        for key in pool.map(obs,[(a.phase,s,l) for s in selected for l in (50,200,1000)]):
            print("completed",key,flush=True)
