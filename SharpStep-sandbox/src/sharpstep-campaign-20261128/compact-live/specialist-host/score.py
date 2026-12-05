"""Audit every host-sink source using the separately frozen full-frame scorer."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
def module(key, location):
    spec = importlib.util.spec_from_file_location(key, location)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

audit = module("prior_write_audit", here.parent / "paced-refine/score.py")
audit.HERE = here
port = here.parents[1] / "student-restoration/heavy-specialist/portable"
sys.path.insert(0, str(port))
scoring = module("new_model", port / "scorer.py")
from adapter import strength, CUTOFF


class MatchedScorer:
    def __init__(self):
        self.model = scoring.Scorer(threads=2)

    def predict(self, raw, guide, keys):
        k = keys[0]
        actual = "rgb_inverse" if k == "rgb" else k
        return {k: self.model.predict(raw, guide, (actual,))[actual]}


net = MatchedScorer()
outputs = []
for line in (here.parent / "order.tsv").read_text().splitlines():
    route, mode = line.split()
    directory = here / "runs/Revise" / route / mode
    metrics = audit.score(directory, net)
    a = json.loads((directory / "actor.json").read_text())
    if mode == "Gyro":
        src = here.parent / "runs" / route / "Photon/vision"
        with np.load(src / "camera-imu.npz") as archive:
            time, rate = archive["measured_s"], archive["imu_flu"]
        scores = []
        for key, trace in a["guide"].items():
            i = int(key)
            n = trace["n"]
            guide = scoring.causal_fields(time[:n], rate[:n], [(i+.5)/30])[0][0]
            scores.append(strength(guide))
        metrics["available_guides"] = len(scores)
        metrics["strong_guides"] = int(np.sum(np.array(scores) >= CUTOFF))
    outputs.append(metrics)
    audit.dump(directory / "metrics.json", metrics)
summary = {}
for mode in ("Photon", "RGB", "Gyro"):
    rows = [x for x in outputs if x["mode"] == mode]
    field = "last_timely"
    ages = np.array([v if v is not None else np.inf for r in rows for v in r["first_age_ms"]])
    summary[mode] = dict(assigned=sum(r["assigned"] for r in rows), on_time=sum(r["first_actual_ontime"] for r in rows),
        p95_ms=audit.rank(ages), enhanced=sum(r[field].get("enhanced", 0) for r in rows),
        reproduced=sum(r["selected_reproduced"] for r in rows), revised=sum(r["revised_actual_ontime"] for r in rows),
        gain_db=np.average([r[field].get("mean_db",0.) for r in rows],weights=[r[field]["n"] for r in rows]),
        pooled_gain_db=float(-10*np.log10(sum(r[field]["chosen_mse_sum"] for r in rows)/sum(r[field]["photon_mse_sum"] for r in rows))),
        yaw_mae=np.average([r["yaw_mae_all_ticks"] for r in rows],weights=[r["scored_yaw_ticks"] for r in rows]),
        strong=sum(r.get("strong_guides",0) for r in rows), available=sum(r.get("available_guides",0) for r in rows))
audit.dump(here / "results.json", dict(summary=summary, routes=outputs))
