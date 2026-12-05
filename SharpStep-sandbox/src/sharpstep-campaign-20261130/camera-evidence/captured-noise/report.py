from pathlib import Path
import json
import numpy as np
from measure import BASE, HERE, PROFILES, physical_profile


def summary(x, weights):
    v = np.asarray(x, dtype="f8")
    return {"mean": float(v.mean()), "ci": np.quantile(weights @ v, [.025, .975]).tolist(), "n_positive": int((v>0).sum())}


def psnr(a):
    if (a <= 0).any():
        return None
    return 10*np.log10(255.**2/a)


def main():
    design = json.loads((BASE / "cfa-camera-transfer/design.json").read_text())
    missions = [m for f in ("train", "holdout") for m in sorted(design["folds"][f])]
    assert len(set(missions)) == 8 and len(design["test"]) == 11
    scores = [[json.loads((HERE / "scores" / m / f"{s}.json").read_text()) for s in design["test"]] for m in missions]
    rng = np.random.default_rng(515226)
    weights = np.concatenate([rng.multinomial(4, np.full(4, .25), 16000) for _ in range(2)], axis=1)/8
    groups = {}
    for iso in PROFILES:
        def collect(*path):
            def get(x):
                s = x[str(iso)]
                for k in path:
                    s = s[k]
                return s
            return np.array([np.mean([get(x) for x in group]) for group in scores])
        arms = scores[0][0][str(iso)]["methods"]
        risks = list(arms["input"]["sites"])
        section = {}
        for tag in arms:
            s = {}
            for r in risks:
                a = collect("methods", tag, "sites", r)
                db = psnr(a)
                s[r] = {"mse": summary(a, weights), "db": None if db is None else summary(db, weights)}
            if tag != "input":
                s["full"] = {"db": summary(psnr(collect("methods", tag, "full_mse")), weights)}
            section[tag] = s
        effects = {}
        for cand, ref in [("compact_profile","classic_profile"),("compact_fixed", "classic_fixed"),
                          ("compact_profile","compact_fixed"),("classic_profile","classic_fixed"),
                          ("wiener_profile","wiener_fixed"),("wiener_profile","mhc"),("compact_profile","input")]:
            e = {}
            for target in risks:
                a, b = [collect("methods", m, "sites", target) for m in (cand, ref)]
                da, db = psnr(a), psnr(b)
                e[target] = {"mse_reduction": summary(b-a, weights),
                             "db": summary(da-db, weights) if da is not None and db is not None else None}
            if ref != "input":
                a,b = [psnr(collect("methods", m, "full_mse")) for m in (cand, ref)]
                e["full"] = {"db": summary(a-b, weights)}
            effects[cand+"_vs_"+ref] = e
        groups[iso] = {"equivalent_dose_read": physical_profile(iso), "methods": section, "effects": effects,
                       "clipping": {k: summary(collect("noise",k),weights) for k in scores[0][0][str(iso)]["noise"]}}
    out = {"missions": missions, "windows":88, "positions_per_window":7, "profiles":5, "replicates_per_position":10,
           "unit":"one mission; 4+4 cluster bootstrap conditional on two pretrained camera folds", "groups": groups}
    (HERE/"results.json").write_text(json.dumps(out, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
