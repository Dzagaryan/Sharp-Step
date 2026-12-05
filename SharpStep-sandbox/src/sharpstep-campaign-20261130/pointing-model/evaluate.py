"""Independently project the tracked object on each applied joint-target timeline."""
from pathlib import Path
import argparse
import importlib.util
import json
import numpy as np

HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("registered_at_tick_scorer", HERE.parent/"closed-loop-pointing/evaluate.py")
prior = importlib.util.module_from_spec(s)
s.loader.exec_module(prior)
MODES = ("learn_visual", "learn_gyro", "gyro_visual")


def dump(path, value):
    path.write_text(json.dumps(value, indent=1, allow_nan=False)+"\n")


def individual(dest, spec, arm):
    row = prior.score(dest, spec, arm)
    writes = prior.read(dest/"vision/pointing.json")["writes"]
    fields = {}
    for name in ("feature_image_ns", "correction_ns"):
        values = [v[name]/1e6 for v in writes if v["frame"] is not None]
        fields[name] = float(np.quantile(values,.95)) if values else None
    row["host_ms_p95"] = fields
    dump(dest/"metrics.json", row)


def summary(rows):
    bank = {s["clip_id"]:{m:prior.read(HERE/"runs"/s["clip_id"]/m/"metrics.json") for m in MODES} for s in rows}
    stats = ("avg", "p95", "yaw_avg", "yaw_p95", "pointing_avg", "pointing_p95", "valid", "visible")
    means = {m:{k:float(np.mean([r[m]["statistics"][k] for r in bank.values()])) for k in stats} for m in MODES}
    pairs = {}
    for a, b in (("learn_gyro", "learn_visual"), ("learn_gyro", "gyro_visual"), ("learn_visual", "gyro_visual")):
        c = {}
        for k in stats:
            x = np.array([r[b]["statistics"][k]-r[a]["statistics"][k] for r in bank.values()])
            if k in ("valid", "visible"):
                x = -x
            draws = np.random.default_rng(651126).choice(x, (20000,len(x)))
            c[k] = dict(gain=float(x.mean()), ci=np.quantile(draws.mean(1),[.025,.975]).tolist(), positive=int((x>0).sum()))
        pairs[a+"-"+b] = c
    t = pairs["learn_gyro-learn_visual"]
    return dict(means=means, pairs=pairs, passed=t["avg"]["ci"][0]>=.020 and t["p95"]["ci"][0]>=.050,
                latency_by_route={rid:{m:{"timing":v["latency"], "compute_ms":v["host_ms_p95"],"status":v["status"]}
                                       for m,v in r.items()} for rid,r in bank.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--one", nargs=2)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        spec = prior.read(HERE.parent/"closed-loop-pointing/design.json")["clips"][0]
        individual(HERE/"smoke", spec, "learn_gyro")
    else:
        rows = prior.read(HERE/"design.json")["clips"]
        if args.one:
            key, arm = args.one
            spec = next(s for s in rows if s["clip_id"]==key)
            individual(HERE/"runs"/key/arm, spec, arm)
        else:
            assert len(rows)==72
            dump(HERE/"results.json", {part:summary([s for s in rows if s["split"]==part]) for part in ("nominal","transfer")})
