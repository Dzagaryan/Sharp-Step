"""Score matching paired methods, with a frozen configuration for every exposure schedule."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=1, allow_nan=False)+"\n")


def collect(phase):
    bank = {}
    for path in sorted((HERE/"data"/phase).glob("*.json")):
        rec = read(path)
        groups = defaultdict(list)
        for row in rec["rows"]:
            groups[row["light"], row["schedule"], row["method"]].append(row)
        assert all(len(rs)==3 for rs in groups.values())
        bank[rec["family"]] = {k: np.mean([v["metrics"] for v in rows], axis=0) for k, rows in groups.items()}
    assert len(bank) == {"dev":12, "transfer":18, "fresh":36}[phase]
    return bank


def select(means, methods):
    return max(methods, key=lambda k: means[k][0])


def summary(phase):
    bank = collect(phase)
    out, selected = {}, {}
    freeze = HERE/"selection.json"
    if phase!="dev":
        selected = read(freeze)
    for light in (50, 200, 1000):
        for sched in ("ordinary", "double"):
            name = f"{light}-{sched}"
            columns = {m: np.array([v[l, s, m] for v in bank.values()])
                       for l, s, m in next(iter(bank.values())) if l==light and s in ("single", sched)}
            means = {k: v.mean(0).tolist() for k, v in columns.items()}
            if phase=="dev":
                available = means.keys()
                def variants(*names):
                    return [m for m in available if m.removesuffix("_gate") in names]
                selected[name] = dict(single=select(means, variants("fixed4", "fixed8", "fixed12", "fixed20")),
                                      visual=select(means, variants("identity", "phase", "dense")),
                                      inertial=select(means, variants("gyro", "gyro_dense")),
                                      plan=select(means, variants("plan")))
            s = selected[name]
            contrasts = {}
            pairs = {"inertial-visual": (s["inertial"], s["visual"]), "visual-single": (s["visual"], s["single"]),
                     "inertial-single": (s["inertial"], s["single"]), "visual-fixed8": (s["visual"], "fixed8"),
                     "plan-pre": (s["plan"], s["plan"].replace("plan", "pre")),
                     "plan-wrong": (s["plan"], s["plan"].replace("plan", "wrong")),
                     "close-plan": ("gyro"+s["plan"].removeprefix("plan"), s["plan"]),
                     "truegeo-visual": ("oracle", s["visual"])}
            for label, (a, b) in pairs.items():
                x = columns[a]-columns[b]
                draw = np.random.default_rng(42516).integers(len(x), size=(20000, len(x)))
                contrasts[label] = dict(arms=[a, b], delta=x.mean(0).tolist(),
                                        intervals=np.quantile(x[draw].mean(1), [.025, .975], axis=0).T.tolist(),
                                        positive=(x>0).sum(0).tolist())
            out[name] = dict(means=means, contrasts=contrasts,
                             families={f:{k: v[j].tolist() for k, v in columns.items()}
                                       for j, f in enumerate(bank)})
            print(name, s, {k: round(v["delta"][0],3) for k,v in contrasts.items()})
    if phase=="dev":
        write(freeze, selected)
    write(HERE/(phase+"-results.json"), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("dev", "transfer", "fresh"))
    summary(p.parse_args().phase)
