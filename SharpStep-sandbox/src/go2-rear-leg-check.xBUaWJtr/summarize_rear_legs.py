"""Compare repeatability of left and right rear foot motion and motor clipping."""

from contextlib import ExitStack
import json
from pathlib import Path
import sys

import numpy as np


root = Path(sys.argv[1])
meta = json.loads((root / "stock" / "metadata.json").read_text())
legacy_meta = json.loads((root / "legacy" / "metadata.json").read_text())
assert legacy_meta == meta
lookup = {name: index for index, name in enumerate(meta["columns"])}
seeds = meta["reset_seeds"]
results = {}
with ExitStack() as stack:
    stock = stack.enter_context(np.load(root / "stock" / "trajectories.npz"))
    legacy = stack.enter_context(np.load(root / "legacy" / "trajectories.npz"))
    data = {key: trials for trials in (stock, legacy) for key in trials.files}
    assert set(data) == {f"{mode}_{seed}" for mode in meta["command_vx_m_s"] for seed in seeds}
    for mode, speed in meta["command_vx_m_s"].items():
        rows = []
        for seed in seeds:
            key = f"{mode}_{seed}"
            trial = data[key][key]
            assert trial.shape == (501, len(lookup)) and np.isfinite(trial).all()
            np.testing.assert_allclose(trial[:, lookup["vx_command_m_s"]], speed)
            measurements = {"seed": seed}
            for side in ("RL", "RR"):
                height = trial[:, lookup[f"height_{side}_foot_m"]]
                force = trial[:, lookup[f"force_{side}_foot_n"]]
                requested = trial[:, lookup[f"requested_nm_{side}_calf_joint"]]
                applied = trial[:, lookup[f"applied_nm_{side}_calf_joint"]]
                target = trial[:, lookup[f"position_target_rad_{side}_calf_joint"]]
                measurements[side] = {
                    "height_p95_minus_p05_mm": float(1000 * (np.quantile(height, .95) - np.quantile(height, .05))),
                    "load_fraction_above_10n": float(np.mean(force > 10)),
                    "calf_clipped_fraction_above_0p05_nm": float(np.mean(np.abs(requested - applied) > 0.05)),
                    "calf_target_p95_minus_p05_rad": float(np.quantile(target, .95) - np.quantile(target, .05)),
                }
            rows.append(measurements)
        results[mode] = {
            side: {metric: float(np.mean([row[side][metric] for row in rows])) for metric in rows[0][side]}
            for side in ("RL", "RR")
        }
        results[mode]["trials"] = rows
(root / "summary.json").write_text(json.dumps({"experiment": meta, "results": results}, indent=2) + "\n")
for condition, record in results.items():
    print(condition)
    for side in ("RL", "RR"):
        print(" ", side, {name: round(value, 4) for name, value in record[side].items()})
