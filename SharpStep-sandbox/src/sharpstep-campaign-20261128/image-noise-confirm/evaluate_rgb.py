"""Score the independently frozen full-RGB arms with paired route-level intervals."""
import argparse
import json
import pickle
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"photon-first"), str(HERE.parent/"rgb-confirm")]
from experiment_noise import ARCHIVE, cal, ex, load_model, mix, sealed_inputs, write_json
from noisy_rgb import NoisyRGBRestorer
from score import mean_rgb_change, metrics

DESIGN = json.loads((HERE/"design.json").read_text())
FIRST = HERE.parent/"photon-first"
PAIRS = (("first_blind", "photon"), ("first_blind", "prior_blind"), ("first_blind", "raw_blind"),
         ("first_C", "first_blind"), ("first_S", "first_blind"), ("first_C", "first_S"), ("photon", "raw"))


def score_routes(keys):
    blind = NoisyRGBRestorer()
    guided = load_model(FIRST/"first_guided.pt")
    raw_blind = load_model(FIRST/"raw_blind.pt")
    prior = load_model(ARCHIVE/"blind.pt")
    with (ARCHIVE/"strength.pkl").open("rb") as f:
        reg = pickle.load(f)["blind"]
    sealed_inputs.PACKAGE = HERE
    for key in keys:
        output = HERE/"scores"/f"{key}.json"
        if output.exists():
            continue
        poses = sealed_inputs.prepare(key)
        with np.load(HERE/"frames"/f"{key}.npz", allow_pickle=False) as z:
            ids, noisy, refs = (z[k] for k in ("frame_id", "noisy", "sharp"))
        lookup = {int(v): j for j, v in enumerate(ids)}
        rows = []
        for i in DESIGN["frame_ids"]:
            j = lookup[i]
            frame = noisy[j]
            photon = cal.base_rgb(frame, True)
            change = mean_rgb_change(frame, noisy[lookup[i-1]])
            preds = dict(raw=frame, photon=photon, first_blind=blind(frame),
                         raw_blind=mix(photon, ex.restore(raw_blind, frame, blind.zero, .02), .25))
            preds["prior_blind"] = cal.apply(prior, reg, frame, blind.zero, True) if change > 4 else photon
            for src in ("S", "C"):
                pred = ex.restore(guided, photon, poses[src+"_joint"][i], .02)
                preds["first_"+src] = mix(photon, pred, .5)
            rows.append(dict(frame=i, change=change, metrics={k: metrics(a, refs[j]) for k, a in preds.items()}))
        write_json(output, rows)
        print("scored", key, flush=True)


def summarize():
    routes = {}
    for spec in DESIGN["clips"]:
        key = spec["clip_id"]
        rows = json.loads((HERE/"scores"/f"{key}.json").read_text())
        assert [r["frame"] for r in rows] == DESIGN["frame_ids"]
        routes[key] = {}
        for method in rows[0]["metrics"]:
            obs = [r["metrics"][method] for r in rows]
            result = {f: np.mean([o[f] for o in obs]) for f in ("psnr", "ssim", "crop8")}
            result["pooled_psnr"] = 10*np.log10(255**2 * sum(o["n"] for o in obs)/sum(o["sse"] for o in obs))
            routes[key][method] = result
    comparisons = {}
    for a, b in PAIRS:
        values = {}
        for metric in next(iter(routes.values()))[a]:
            x, y = (np.array([r[m][metric] for r in routes.values()]) for m in (a, b))
            difference = x-y
            h = t.ppf(.975, len(x)-1)*np.std(difference, ddof=1)/np.sqrt(len(x))
            values[metric] = dict(left=x.mean(), right=y.mean(), delta=difference.mean(),
                                  ci95=[difference.mean()-h, difference.mean()+h], positive_routes=int((difference>0).sum()))
        comparisons[a+"-"+b] = values
    assert len(routes) == 45 and len(list((HERE/"convergence").glob("*.json"))) == 9
    write_json(HERE/"results.json", dict(routes=routes, contrasts=comparisons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["score", "summarize"])
    parser.add_argument("ids", nargs="*")
    args = parser.parse_args()
    if args.phase == "score":
        score_routes(args.ids or [c["clip_id"] for c in DESIGN["clips"]])
    else:
        summarize()
