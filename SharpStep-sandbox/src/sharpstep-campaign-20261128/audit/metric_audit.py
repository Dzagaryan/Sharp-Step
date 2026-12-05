"""Recompute the GS20 development contrasts under two PSNR estimands."""
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "gs20-estimated-motion-training-v1"
FILES = ("ordinary-frames.json", "gate-test-frames.json", "gate-validation.json")
SEEDS = (6119, 6120)


def read(name):
    return json.loads((ARCHIVE / name).read_text())


def mse_score(values):
    return -10 * math.log10(mean(10 ** (-v / 10) for v in values))


def paired(route_effects):
    values = list(route_effects)
    assert len(values) == 10
    # Two-sided 95% t-interval, 9 degrees of freedom.
    m, se = mean(values), stdev(values) / math.sqrt(10)
    return dict(delta=m, ci95=[m-2.2621571628540993*se, m+2.2621571628540993*se])


def main():
    original = {(r["group"], r["frame"]): r["metrics"] for r in read(FILES[0])}
    gates = read(FILES[1])
    thresholds = read(FILES[2])["threshold"]
    scores = defaultdict(lambda: defaultdict(list))
    for r in gates:
        route = r["group"]
        v = original[route, r["frame"]]
        base = v["raw"][0]
        scores["raw"][route].extend([base]*len(SEEDS))
        scores["blind"][route].extend([v["cal_blind"][0] if r["change"]>thresholds["blind"] else base]*len(SEEDS))
        for s in SEEDS:
            for name, guide, gate in [("full_command", "C_joint", -1),
                                      ("select_command", "C_joint", thresholds["command"]),
                                      ("select_sensor", "S_joint", thresholds["sensor"]),
                                      ("sensor_common", "S_joint", thresholds["command"])]:
                psnr = v[f"mixed-{s}/cal/{guide}"][0] if r["change"]>gate else base
                scores[name][route].append(psnr)
    assert len(gates) == 150 and sum(map(len,scores["raw"].values())) == 300
    pairs = [("full_command","raw"),("select_command","raw"),("select_command","select_sensor"),
             ("select_command","sensor_common"),("select_command","blind")]
    out = {"inputs_sha256":{name:hashlib.sha256((ARCHIVE/name).read_bytes()).hexdigest() for name in FILES},
           "routes":len(scores["raw"]), "frames":len(gates), "paired_contrasts":{}}
    for left,right in pairs:
        a,b = scores[left],scores[right]
        out["paired_contrasts"][f"{left}-{right}"] = {
            "mean_frame_psnr":paired(mean(a[r])-mean(b[r]) for r in a),
            "route_pooled_psnr":paired(mse_score(a[r])-mse_score(b[r]) for r in a),
            "all_pixels_pooled_psnr":mse_score([v for row in a.values() for v in row])
                                    -mse_score([v for row in b.values() for v in row])}
    (HERE/"metric_audit.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
