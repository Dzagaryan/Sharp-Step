"""Apply the previously frozen four-stream optical evaluation to the time-prediction trials."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "north-star-point-time-native-confirm-v1"
sys.path.insert(0, str(HERE.parent / "north-star-ready-point-near-optics-v1"))
import measure
import summarize

MODES = ("H", "GI", "GCI", "C")


def score_route(task):
    cv2.setNumThreads(1)
    measure.NATIVE = NATIVE
    measure.ARMS = tuple("ready-" + m for m in MODES)
    measure.one(task)


def aggregate(folder):
    summarize.SOURCES = {m: ("ready-"+m, "post", "affine") for m in MODES}
    pairs = [("H","GI"), ("GI","GCI"), ("GI","C"), ("H","C"), ("H","GCI")]
    for m in MODES:
        for ref, stream, tracker in (("LK","post","lk"), ("RAW","raw","affine"),
                                      ("sharp","sharp","affine")):
            alt = m+"_"+ref
            summarize.SOURCES[alt] = ("ready-"+m,stream,tracker)
            pairs.append((m,alt))
    summarize.PAIRS = pairs
    return summarize.summarize(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    d = json.loads((NATIVE/"design.json").read_text())
    assert len(d["assignments"]) == 28 and len(d["clips"]) == 7
    out = args.out.resolve()
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(score_route, [(c["clip_id"], out/"scores") for c in d["clips"]]))
    (out/"results.json").write_text(json.dumps(aggregate(out/"scores"), sort_keys=True, indent=1, allow_nan=False)+"\n")
