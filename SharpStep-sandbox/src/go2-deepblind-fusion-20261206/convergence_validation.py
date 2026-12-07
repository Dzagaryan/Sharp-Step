"""Compare two matched training schedules on families outside checkpoint selection."""
import csv
from copy import copy
import numpy as np
from calibrated_motion import DevelopmentInputs, OpticalFusion, SEED, configure, score, torch
from study_data import HERE, ARMS, write_rows

ROOT = HERE / "long-budget"
PAIRS = (("rgb", "full"), ("rgb", "path"), ("path", "path_commands"),
         ("path_commands", "full"), ("path_sensors", "full"))

def load_frames(path):
    with path.open() as stream:
        return {(r["family"], r["route"], r["frame"]): float(r["mse"]) for r in csv.DictReader(stream)}

def compare(before, after):
    if before.keys() != after.keys():
        raise ValueError("Mismatched validation frames")
    families = sorted({key[0] for key in before})
    mse = np.array([[np.mean([scores[key] for key in before if key[0] == family])
                     for scores in (before, after)] for family in families])
    draws = np.random.default_rng(126206).integers(len(mse), size=(20000, len(mse)))
    m0, m1 = mse.mean(0)
    a, b = mse[draws].mean(1).T
    lo, hi = np.quantile(100 * (1 - b / a), (.025, .975))
    return dict(frames=len(before), families=len(families), mse_base=m0, mse_new=m1,
                gain=100 * (1 - m1 / m0), low=lo, high=hi)

def main():
    configure()
    source = DevelopmentInputs("development_validation")
    newer = copy(source)
    newer.hard = source.new_hard
    values = {}
    for budget, regime in ((1200, "calibration"), (4800, "long-budget")):
        for arm in ARMS:
            weights = HERE / regime / "fits" / f"usr-{arm}-{SEED}"
            metric = HERE / regime / "maneuver-validation" / f"{regime}-usr-{arm}.csv"
            if not metric.is_file():
                if budget == 1200:
                    raise RuntimeError(f"Missing short-schedule reference {metric}")
                model = OpticalFusion("usr").cuda().eval()
                model.load_state_dict(torch.load(weights/"best.pt", weights_only=True, map_location="cpu"))
                write_rows(metric, score(model, newer, arm))
                del model
            for split, path in (("historical", weights / "validation.csv"), ("maneuvers", metric)):
                values[budget, split, arm] = load_frames(path)
    rows = []
    for split in ("historical", "maneuvers"):
        for budget in (1200, 4800):
            for base, arm in PAIRS:
                rows.append(dict(split=split, budget_base=budget, budget_new=budget, base=base, arm=arm,
                                 **compare(values[budget, split, base], values[budget, split, arm])))
        for arm in ARMS:
            rows.append(dict(split=split, budget_base=1200, budget_new=4800, base=arm, arm=arm,
                             **compare(values[1200, split, arm], values[4800, split, arm])))
    write_rows(ROOT/"validation-gains.csv", rows)
    print("Paired comparisons", len(rows), flush=True)

if __name__ == "__main__":
    main()
