"""Secondary route-level PSNR and specificity of the adaptive exposure."""
import numpy as np
from evaluate import HERE, interval_scores, read, save, summarize

cases = [read(p) for p in sorted((HERE / "cases").glob("*.json"))]
seeds = sorted({c["seed"] for c in cases})
all_routes = []
for seed in seeds:
    chosen = [c for c in cases if c["seed"] == seed]
    assert len(chosen) == 3
    rows = list(interval_scores(chosen))
    tab = {arm: summarize([r for r in rows if r["arm"] == arm and not r["ideal"]]) for arm in ("S8", "S2", "C")}
    difference = {m: tab["C"][m] - max(tab["S2"][m], tab["S8"][m]) for m in ("full", "crop")}
    all_routes.append(dict(seed=seed,arms=tab,adaptive_over_best_common_setting_db=difference))
quality = {}
for metric in ("full", "crop"):
    gaps = [r["adaptive_over_best_common_setting_db"][metric] for r in all_routes]
    quality[metric] = {"average_frame36_db":float(np.mean(gaps)), "minimum_route_frame36_db":min(gaps),
                       "lower_order3_frame36_db":sorted(gaps)[2], "average_window_db":float(np.mean(gaps)/12)}
save(HERE / "paired-quality.json", dict(quality=quality, per_route=all_routes))
