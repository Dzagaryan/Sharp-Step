"""Apply the registered route-paired joint contrasts to the fast wall-clock Photon implementation."""
import json
from pathlib import Path

import numpy as np

from analyze_live_goal import REPS, contrasts, estimates, finite
from render import write_json


def main():
    runs = Path(__file__).resolve().parents[1] / "runs"
    wall = runs / "north-star-wall-clock-v1"
    optical = json.loads((wall / "photon-tile-results.json").read_text())
    assert optical["optical_and_noise_qa"]["parallel"]["all_done_and_passed"]
    cases = optical["series"]["parallel"]["arms"]
    deadline = json.loads((wall / "tiles-parallel-action-deadlines.json").read_text())["by_arm"]
    design = json.loads((runs / "north-star-live-confirm-v1/design.json").read_text())
    routes = [clip["clip_id"] for clip in design["clips"]]
    terrain = np.array([clip["surface"] for clip in design["clips"]])
    primary = "-".join(design["primary"])
    data = {}
    for name, case in cases.items():
        clocks = {r["clip"]: r for r in deadline[name]["routes"]}
        assert sorted(clocks) == sorted(case["by_seed"]) == routes
        quality = []
        ages = []
        on_time = []
        for clip in routes:
            row = case["by_seed"][clip]
            q = row["quality"]["output"]
            assert q["eligible_tracks"] > 0 and clocks[clip]["n"] == design["frames"]
            quality.append([q["endpoint_px_at_192"], q["retained_fraction"], q["mean_frame_psnr_db"]])
            ages.append([age if age is not None else np.inf for age in clocks[clip]["ages_ms"]])
            on_time.append(clocks[clip]["by_nominal_host_deadline"] / design["frames"])
        data[name] = (np.array(quality), np.array(ages), np.array(on_time), [])
    assert len(data) == 3 and len(routes) == 12
    rng = np.random.default_rng(265902)
    samples = []
    for surface in sorted(set(terrain)):
        indices = np.flatnonzero(terrain == surface)
        samples.append(rng.choice(indices, (REPS, len(indices))))
    point = estimates(data, np.arange(len(routes))[None, :])
    observed, references = contrasts(point, primary)
    boot, _ = contrasts(estimates(data, np.column_stack(samples)), primary)
    names = list(observed)
    matrix = np.column_stack([boot[k] for k in names])
    location = np.array([observed[k][0] for k in names])
    valid = np.isfinite(matrix).all(axis=0) & np.isfinite(location)
    scales = np.full(len(names), np.nan)
    scales[valid] = matrix[:, valid].std(axis=0, ddof=1)
    variable = valid & (scales > 1e-10)
    z = np.abs((matrix[:, variable] - location[variable]) / scales[variable])
    critical = np.quantile(z.max(axis=1), .95)
    bounds = {key: {"estimate": finite(location[i]), "lower": finite(location[i] - critical * scales[i]),
                    "upper": finite(location[i] + critical * scales[i]), "finite_resamples": int(np.isfinite(matrix[:, i]).sum())}
              for i, key in enumerate(names)}
    fields = ["epe_px192", "retention", "psnr_db", "p95_age_ms", "fraction_by_action_deadline"]
    result = {"scope": "Secondary host-clock test. Same twelve routes, three eligible implementations examined, noise-law-matched tiled camera. Duplicate runs with new scheduling are not new route clusters. No pooled claim across clocks or camera RNGs.",
              "primary": primary, "reference": references, "max_z": float(critical), "paired_terrain_stratified_resamples": REPS,
              "metrics": {key: dict(zip(fields, map(finite, values[0]))) for key, values in point.items()},
              "simultaneous_95": bounds}
    write_json(wall / "tile-joint-inference.json", result)


if __name__ == "__main__":
    main()
