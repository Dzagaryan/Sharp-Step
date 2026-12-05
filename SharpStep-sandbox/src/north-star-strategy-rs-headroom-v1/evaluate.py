"""Measure sharp-reference headroom on the actual rolling-shutter sensor paths."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MATCH = HERE.parent / "four-stage-command-matched-slow-v1"
sys.path.insert(0, str(MATCH))
from match import D, IDS, SOURCE, geometry, interval, track

DONORS = ("B-gyro", "V-gyro")
MODES = ("sharp", "raw", "post")
SUPPORTS = ("eligible", "visible", "initial")


def evaluate_case(task):
    spec, donor = task
    route = spec["clip_id"]
    case = SOURCE / "cases" / f"{route}-{donor}"
    with np.load(case / "vision/frames.npz") as archive:
        raw, post, centers = archive["raw"], archive["enhanced"], archive["centers_s"]
    sharp, data = geometry(case, spec, centers)
    data["gray"] = {
        name: np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in source])
        for name, source in zip(MODES, (sharp, raw, post), strict=True)
    }
    rows = []
    for start in IDS[::12]:
        xyz, tags = track.landmarks(data, start)
        tracked = track.track(data, start, xyz, tags)
        row = dict(route=route, donor=donor, start=start, lost=tracked["lost"])
        masks = dict(eligible=tracked["eligible"], visible=tracked["visible"],
                     initial=np.ones(len(xyz), dtype=bool))
        for key, mask in masks.items():
            n = int(mask.sum())
            row[key] = dict(n=n)
            for mode in MODES:
                row[key][mode] = dict(epe=float(tracked["errors"][mode][mask].mean()) if n else None,
                                      ret=float(100*tracked["alive"][mode][mask].mean()) if n else None)
        rows.append(row)
    return rows


def summarize(rows):
    summary = {}
    for donor in DONORS:
        case = [row for row in rows if row["donor"] == donor]
        summary[donor] = {}
        for kind in SUPPORTS:
            route_scores = {}
            for route in sorted({r["route"] for r in case}):
                windows = [r[kind] for r in case if r["route"] == route and r[kind]["n"]]
                if windows:
                    route_scores[route] = {mode: {
                        key: float(np.mean([w[mode][key] for w in windows])) for key in ("epe","ret")
                    } for mode in MODES}
            def values(mode, key):
                return np.array([route[mode][key] for route in route_scores.values()])
            means = {m:{k:interval(values(m,k)) for k in ("epe","ret")} for m in MODES}
            gains = {m:dict(epe=interval(values(m,"epe")-values("sharp","epe")),
                            ret=interval(values("sharp","ret")-values(m,"ret"))) for m in ("raw","post")}
            summary[donor][kind] = dict(windows_supported=sum(r[kind]["n"]>0 for r in case),
                                        n_points=sum(r[kind]["n"] for r in case),route_scores=route_scores,
                                        means=means,sharp_gains=gains,
                                        secondary_post_vs_raw=dict(
                                            epe=interval(values("raw","epe")-values("post","epe")),
                                            ret=interval(values("post","ret")-values("raw","ret"))))
    return summary


def main():
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(2) as pool:
        groups = pool.map(evaluate_case, [(s,d) for s in D["clips"] for d in DONORS])
        rows = [r for group in groups for r in group]
    with (MATCH/"windows.csv").open() as fp:
        previous = {(r["donor"],r["route"],int(r["start"])):r for r in csv.DictReader(fp) if r["mode"]=="source"}
    assert len(previous)==len(rows)==60
    for row in rows:
        old = previous[row["donor"],row["route"],row["start"]]
        w = row["eligible"]
        assert int(old["n"]) == w["n"]
        for oldkey, key in [("epe","epe"), ("retention_pp","ret")]:
            if w["n"]:
                np.testing.assert_allclose(w["post"][key],float(old[oldkey]),rtol=0,atol=1.e-11)
            else:
                assert old[oldkey]==""
    result = summarize(rows)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (HERE/"windows.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    for d,s in result.items():
        print(d)
        for k,b in s.items():
            print(k,b["windows_supported"],b["n_points"],b["sharp_gains"])


if __name__=="__main__":
    main()
