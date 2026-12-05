"""Summarize paired frame results with routes or turn families as sampling units."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
METRICS = ("psnr", "ssim", "crop8_psnr")
SEEDS = (6119, 6120)
WORKING = ("S_joint", "C_joint")
OLD = {"oracle":"rapid", "S_joint":"sensor", "C_joint":"command_sensor"}
OLD_CAL = {"oracle":"cal_truth", "S_joint":"cal_sensor", "C_joint":"cal_command_sensor"}


def keys(arm, guides=WORKING, calibrated=False, seeds=SEEDS):
    if arm == "archive":
        lookup = OLD_CAL if calibrated else OLD
        return [lookup[g] for g in guides]
    prefix = "cal/" if calibrated else ""
    return [f"{arm}-{s}/{prefix}{g}" for s in seeds for g in guides]


def pairs(rows, left, right):
    groups = defaultdict(list)
    width = min(len(rows[0]["metrics"][k]) for k in left+right)
    for row in rows:
        m = row["metrics"]
        x = np.mean([m[k][:width] for k in left], axis=0)
        y = np.mean([m[k][:width] for k in right], axis=0)
        groups[row["group"]].append([x,y])
    av = np.stack([np.mean(v,axis=0) for v in groups.values()])
    diff = av[:,0] - av[:,1]
    n = len(av)
    mu = np.mean(diff, axis=0)
    half = t.ppf(.975, n-1)*np.std(diff, axis=0, ddof=1)/np.sqrt(n)
    return dict(groups=n, frames=len(rows), **{
        name: dict(left=float(av[:,0,j].mean()),right=float(av[:,1,j].mean()),
                   difference=float(mu[j]),ci95=[float(mu[j]-half[j]),float(mu[j]+half[j])],
                   positive_groups=int((diff[:,j]>0).sum()))
        for j,name in enumerate(METRICS[:width])})


def summary(rows):
    comparisons = {}
    for cal in (False, True):
        name = "cal" if cal else "full"
        for kind, guides in (("working",WORKING),("sensor",("S_joint",)),("command",("C_joint",)),
                             ("truth",("oracle",))):
            mixed, exact, old = [keys(arm,guides,cal) for arm in ("mixed","exact","archive")]
            for label, a, b in (("mixed-exact",mixed,exact),("mixed-archive",mixed,old),
                                ("exact-archive",exact,old),("mixed-base",mixed,["base"]),
                                ("mixed-blind",mixed,["cal_blind" if cal else "rapid_blind"])):
                comparisons[f"{name}/{kind}/{label}"] = pairs(rows,a,b)
        comparisons[f"{name}/mixed/command-sensor"] = pairs(rows,keys("mixed",("C_joint",),cal),
                                                            keys("mixed",("S_joint",),cal))
        comparisons[f"{name}/mixed/truth-command"] = pairs(rows,keys("mixed",("oracle",),cal),
                                                            keys("mixed",("C_joint",),cal))
    for seed in SEEDS:
        comparisons[str(seed)] = pairs(rows,keys("mixed",seeds=[seed]),keys("exact",seeds=[seed]))
    return comparisons


if __name__ == "__main__":
    result = {}
    for domain in ("ordinary","noisy"):
        rows = json.loads((HERE / f"{domain}-frames.json").read_text())
        result[domain] = summary(rows)
        if domain == "ordinary":
            result["ordinary_fast"] = summary([r for r in rows if r["fast"]])
    (HERE/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
