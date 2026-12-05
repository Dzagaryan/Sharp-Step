"""Fit under leave-family-out splits and evaluate a frozen shutter policy."""
from pathlib import Path
import argparse
import json
import numpy as np

HERE = Path(__file__).resolve().parent
RT = np.random.default_rng
METHODS = ("constant", "scene", "sensor_scalar", "plan_scalar", "sensor_otf", "plan_otf", "wrong_otf", "truth_otf")
DURATIONS = (4, 8, 12, 20)
LIGHTS = (50, 200, 1000)
BRANCHES = ("keep", "zero", "reverse")


def features(row, model):
    source, _, kind = model.partition("_")
    f = row["features"].get(source, row["features"]["sensor"])
    ms = row["duration"]
    # Separate intercept for each setting. Additional cues allow the preference
    # for short vs long exposure to vary with scene and predicted smear.
    one = np.array([float(ms == d) for d in DURATIONS])
    x = list(one)
    if model != "constant":
        x.extend(one*f["mean"])
        x.extend(one*np.log(max(f["texture"], 1e-12)))
    if kind:
        x.extend([np.log1p(f["scalar"])])
    if kind == "otf":
        x.extend([np.log1p(f["otf"]*65025.)])
    return x


def fit(rows, model):
    # Regress relative dB between the four candidate durations per scene,
    # which eliminates unknown nuisance quality common to all four.
    x = np.array([features(r, model) for r in rows], float).reshape(-1, 4, len(features(rows[0], model)))
    y = np.array([np.mean(np.asarray(r["metrics"])[:2, 0]) for r in rows]).reshape(-1, 4)
    x = (x-x.mean(1, keepdims=True)).reshape(-1, x.shape[-1])
    y = (y-y.mean(1, keepdims=True)).ravel()
    scales = x.std(0).clip(.00001)
    z = x/scales
    w = np.linalg.solve(z.T@z + .10*len(z)*np.eye(z.shape[1]), z.T@y)
    return (w/scales).tolist()


def ordered(record, light):
    lookup = {(r["branch"], r["duration"]): r for r in record["rows"] if r["light"] == light}
    assert len(lookup) == 12
    return [lookup[b, d] for b in BRANCHES for d in DURATIONS]


def train(records, light):
    rows = [r for fam in records for r in ordered(fam, light)]
    return {m: fit(rows, m) for m in METHODS}


def evaluate(rec, light, weights):
    rows = ordered(rec, light)
    y = np.array([r["metrics"] for r in rows]).reshape(3, 4, 4, 2)
    train_q, eval_q = y[:, :, :2, 0].mean(2), y[:, :, 2:, :].mean(2)
    dec = {}
    for m in METHODS:
        # A permuted packet is a perturbation of the deployed policy. Do not fit its weights separately.
        w = weights["plan_otf" if m == "wrong_otf" else m]
        pred = (np.array([features(r, m) for r in rows]) @ w).reshape(3, 4)
        dec[m] = pred.argmax(1)
    dec.update(oracle_branch_split=train_q.argmax(1), oracle_branch_empirical=eval_q[:, :, 0].argmax(1),
               oracle_common_split=np.repeat(train_q.mean(0).argmax(), 3),
               oracle_common_empirical=np.repeat(eval_q[:, :, 0].mean(0).argmax(), 3))
    for j, d in enumerate(DURATIONS):
        dec["fixed"+str(d)] = np.array([j]*3)
    out = {}
    for m, ix in dec.items():
        vals = eval_q[np.arange(3), ix]
        out[m] = dict(full=float(vals[:, 0].mean()), crop=float(vals[:, 1].mean()),
                      choices=[DURATIONS[i] for i in ix])
    return out


def summary(records):
    n = len(records)
    draw = RT(291113).integers(n, size=(20000, n))
    means, contrasts = {}, {}
    for m in records[0]:
        means[m] = {k: float(np.mean([r[m][k] for r in records])) for k in ("full", "crop")}
        means[m]["families_change_by_branch"] = sum(len(set(r[m]["choices"]))>1 for r in records)
    comparisons = [("plan_otf", m) for m in ("sensor_otf", "scene", "sensor_scalar", "plan_scalar", "constant", "wrong_otf")]
    comparisons += [("sensor_otf", "constant"), ("sensor_otf", "sensor_scalar"), ("truth_otf", "sensor_otf"),
                    ("oracle_branch_split", "oracle_common_split"), ("oracle_branch_empirical", "oracle_common_empirical"),
                    ("oracle_branch_split", "sensor_otf"), ("oracle_common_split", "constant")]
    for a, b in comparisons:
        contrasts[a+"-"+b] = {}
        for k in ("full", "crop"):
            x = np.array([r[a][k]-r[b][k] for r in records])
            contrasts[a+"-"+b][k] = dict(delta=float(x.mean()), ci=np.quantile(x[draw].mean(1), [.025, .975]).tolist(),
                                          positive=int((x>0).sum()))
    return dict(means=means, contrasts=contrasts)


def main(phase):
    records = [json.loads(p.read_text()) for p in sorted((HERE/"data"/phase).glob("*.json"))]
    assert len(records) == {"dev": 12, "transfer": 18, "fresh": 36}[phase]
    weights_file = HERE/"weights.json"
    if phase == "dev":
        w = {str(l): train(records, l) for l in LIGHTS}
        weights_file.write_text(json.dumps(w, indent=1)+"\n")
    else:
        w = json.loads(weights_file.read_text())
    out = {}
    for light in LIGHTS:
        results = {}
        for i, rec in enumerate(records):
            fit_weights = train(records[:i]+records[i+1:], light) if phase=="dev" else w[str(light)]
            results[rec["family"]] = evaluate(rec, light, fit_weights)
        out[light] = dict(summary=summary(list(results.values())), families=results)
    (HERE/(phase+"-results.json")).write_text(json.dumps(out, indent=1, allow_nan=False)+"\n")
    for light, item in out.items():
        c = item["summary"]["contrasts"]
        print(light, {m: round(c[m]["full"]["delta"], 5) for m in
                      ("plan_otf-sensor_otf", "plan_otf-constant", "plan_otf-wrong_otf",
                       "oracle_branch_split-oracle_common_split", "oracle_branch_split-sensor_otf")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("dev", "transfer", "fresh"))
    main(p.parse_args().phase)
