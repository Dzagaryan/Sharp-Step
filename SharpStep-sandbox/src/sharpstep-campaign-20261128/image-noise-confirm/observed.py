"""Apply the frozen operators to the records available before the native reset."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PREFIX = HERE/"prefix"
KEYS = [c["clip_id"] for c in json.loads((HERE/"design.json").read_text())["clips"]]


def measure_prefix():
    import capture_area
    import evaluate_rgb
    design = json.loads((PREFIX/"design.json").read_text())
    assert len(design["frame_ids"]) == 11
    capture_area.HERE = evaluate_rgb.HERE = PREFIX
    capture_area.DESIGN = evaluate_rgb.DESIGN = design
    (PREFIX/"scores").mkdir(exist_ok=True)
    capture_area.capture(design["clips"][0])
    evaluate_rgb.score_routes(["34"])


def optics():
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    (HERE/"scores").mkdir(exist_ok=True)
    cores = (18, 19, 28, 29)
    def lane(j):
        for k in KEYS[j::len(cores)]:
            cmds = [("capture_area.py",[k]), ("evaluate_rgb.py",["score",k])] if k != "34" else [("observed.py",["prefix"])]
            for script, args in cmds:
                subprocess.run(["taskset", "-c", str(cores[j]), sys.executable, "-B", str(HERE/script), *args], check=True)
    with ThreadPoolExecutor(len(cores)) as pool:
        list(pool.map(lane,range(len(cores))))


def published(args):
    import published_gyro
    if args[0] == "prefix":
        published_gyro.HERE = PREFIX
        published_gyro.DEST = PREFIX/"published"
        published_gyro.IDS = json.loads((PREFIX/"design.json").read_text())["frame_ids"]
        selected = ["34"]
    elif args[0] == "list":
        selected = args[1:]
    else:
        selected = [k for k in KEYS[int(args[0])::2] if k != "34"]
    # score_lane selects each second assignment. Separators are never visited.
    published_gyro.CLIPS = [v for key in selected for v in (key, None)]
    published_gyro.score_lane(0)


def summarize():
    from evaluate_rgb import PAIRS
    from render import write_json
    rows = {}
    all_ids = list(range(5,150,10))
    n_frames = {}
    for k in KEYS:
        path = PREFIX if k == "34" else HERE
        scores = json.loads((path/"scores"/f"{k}.json").read_text())
        pub = json.loads((path/"published"/f"{k}.json").read_text())
        assert [r["frame"] for r in scores] == [r["frame"] for r in pub] == (all_ids[:11] if k=="34" else all_ids)
        n_frames[k] = len(scores)
        rows[k] = {}
        for method in list(scores[0]["metrics"])+["deepgyro"]:
            sample = pub if method == "deepgyro" else [r["metrics"][method] for r in scores]
            val = {m:np.mean([r[m] for r in sample]) for m in ("psnr","ssim","crop8")}
            val["pooled_psnr"] = 10*np.log10(255**2*sum(r["n"] for r in sample)/sum(r["sse"] for r in sample))
            rows[k][method] = val
    assert sum(n_frames.values()) == 671 and len(list((HERE/"convergence").glob("*.json"))) == 9
    pairs = PAIRS + tuple((k,"deepgyro") for k in ("first_blind","first_C","first_S","photon"))
    result = {}
    missing = {}
    for a,b in pairs:
        name = a+"-"+b
        result[name] = {}
        for stage, keys in (("complete_routes",[k for k in KEYS if k!="34"]), ("observed_routes", KEYS)):
            result[name][stage] = {}
            for metric in rows["01"][a]:
                x,y = (np.asarray([rows[k][src][metric] for k in keys]) for src in (a,b))
                d = x-y
                half = t.ppf(.975,len(keys)-1)*d.std(ddof=1)/np.sqrt(len(keys))
                result[name][stage][metric] = dict(left=x.mean(),right=y.mean(),delta=d.mean(),
                        ci95=[d.mean()-half,d.mean()+half],positive_routes=int((d>0).sum()))
        total = sum((rows[k][a]["psnr"]-rows[k][b]["psnr"])*n_frames[k] for k in KEYS)
        missing[name] = {str(threshold):(675*threshold-total)/4 for threshold in (0.,.2)}
    write_json(HERE/"observed-results.json",dict(routes=rows, contrasts=result, frames_by_route=n_frames,
               needed_mean_psnr_delta_on_4_missing=missing))


if __name__ == "__main__":
    phase = sys.argv[1]
    if phase == "prefix":
        measure_prefix()
    elif phase == "optics":
        optics()
    elif phase == "published":
        published(sys.argv[2:])
    elif phase == "summarize":
        summarize()
    else:
        raise ValueError(phase)
