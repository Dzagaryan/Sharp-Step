"""Independently recover the command features directly from physical-bus recordings."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASES = {
    "TRAIN": HERE.parent / "north-star-moving-target-wide-dev-v1",
    "DEV": HERE.parent / "north-star-moving-target-anticipation-dev-v1",
}

def read(path):
    return json.loads(path.read_text())

def probability(vector, model):
    score = model["bias"]
    for v, mu, sd, w in zip(vector, model["mean"], model["scale"], model["weights"], strict=True):
        score += min(5.0, max(-5.0, (v - mu) / sd)) * w
    return 1.0 / (1.0 + math.exp(-min(50, max(-50, score))))

def verify(folder):
    models = read(folder / "models.json")
    predictions = read(folder / "predictions.json")
    results = read(folder / "results.json")
    summary = {}
    for split, records in predictions.items():
        paths = BASES[split]
        checked = 0
        leads = []
        ages = []
        max_error = 0.0
        for route in sorted({r["route"] for r in records}):
            path = paths / "cases" / (route + "-base") / "physics/trajectory.npz"
            with np.load(path) as data:
                issued = data["joint_target_issued_s"]
                times = issued[issued >= 0]
                yaw = data["body_command_m_s_rad_s"][0, issued >= 0, 2].astype(float)
                goals = data["joint_target_issued_rad"][0, issued >= 0].astype(float)
                np.testing.assert_array_equal(times, data["body_command_issued_s"][issued >= 0])
            for r in (item for item in records if item["route"] == route):
                if r["common"]:
                    leads.append(1000 * (r["tick"] / 50 - r["c"]))
                for early in (False, True):
                    cutoff = r["c"] if early else (None if r["tick"] is None else r["tick"] / 50)
                    idx = [] if cutoff is None else [i for i, t in enumerate(times) if t < cutoff - 1.e-8][-5:]
                    suffix = "_center" if early else ""
                    if len(idx) < 5:
                        assert all(k + suffix not in r["risk"] for k in ("J", "Y", "Q"))
                        continue
                    issuing = r["source"]["center_prior" if early else "issued_prior"]
                    np.testing.assert_allclose(issuing, times[idx[-1]], rtol=0, atol=1.e-8)
                    if early:
                        ages.append(1000 * (cutoff - issuing))
                    current_yaw = yaw[idx[-1]]
                    yaw_mean = sum(yaw[i] for i in idx) / 5
                    current_goals = goals[idx[-1]].tolist()
                    goal_means = [sum(goals[i, j] for i in idx) / 5 for j in range(12)]
                    values = {"Y": [current_yaw, yaw_mean], "Q": current_goals + goal_means,
                              "J": [current_yaw] + current_goals + [yaw_mean] + goal_means}
                    for k, v in values.items():
                        p = probability(v, models[k])
                        delta = abs(p - r["risk"][k + suffix])
                        max_error = max(delta, max_error)
                        assert delta < 1e-13
                        checked += 1
        rank_checks = 0
        for model, stats in results["metrics"][split]["common"].items():
            rows = [r for r in records if r["common"] and model in r["risk"]]
            positive = [r["risk"][model] for r in rows if r["label"]]
            negative = [r["risk"][model] for r in rows if not r["label"]]
            auc = sum((a>b) + 0.5*(a==b) for a in positive for b in negative)/(len(positive)*len(negative))
            ap = np.mean([sum(x>=p for x in positive)/sum(r["risk"][model]>=p for r in rows) for p in positive])
            np.testing.assert_allclose([auc,ap], [stats["pooled"]["auc"],stats["pooled"]["ap"]], rtol=0, atol=1e-13)
            rank_checks += 1
        summary[split] = dict(rows=len(records), physical_command_risks_checked=checked,
                              max_risk_absolute_error=max_error, rank_metrics_checked=rank_checks,
                              last_issue_age_at_center_ms=np.percentile(ages,[0,50,100]).tolist(),
                              center_to_actual_use_common_ms=np.percentile(leads,[0,50,100]).tolist())
    (folder/"verification.json").write_text(json.dumps(summary,indent=2)+"\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE)
    verify(parser.parse_args().out)
