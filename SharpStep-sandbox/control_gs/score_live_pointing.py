"""Evaluate the executed steering task from the ground-truth optical target at each frame."""
import argparse
import json
from pathlib import Path

import numpy as np
from render import write_json


def run(root):
    design = json.loads((root / "design.json").read_text())
    arms = ["motion_c-photon_c", "motion_s-photon_s"]
    ids = [r["clip_id"] for r in design["clips"]]
    if root.name == "north-star-sustained-discovery-v1":
        for clip, arm in design["order"]:
            if not (root / "cases" / f"{clip}-{arm}" / "load-after.txt").is_file():
                raise RuntimeError("The independent study is still collecting observations")
    assert design["frames"] == 900
    rows = {}
    goal_u = 250.0  # Exact setpoint of the frozen ServoVision.steer controller.
    loss = max(goal_u, 383.0 - goal_u)
    for clip in ids:
        rows[clip] = {}
        for arm in arms:
            case = root / "cases" / f"{clip}-{arm}"
            if (case / "failed-exit-code.txt").exists() or not (case / "vision/frames.npz").exists():
                rows[clip][arm] = dict(visible_frames=0, n=900, mean_target_error_px=loss,
                                       p95_target_error_px=loss, acquisition_failed=True)
                continue
            with np.load(case / "vision/frames.npz") as pose_log:
                # Renderer evaluated object ID 3 at the center of each actual exposure.
                x = pose_log["box_center_x"]
            assert x.shape == (900,)
            visible = np.isfinite(x)
            assert np.all((x[visible] >= 0) & (x[visible] <= 383))
            err = np.where(visible, np.abs(x - goal_u), loss)
            rows[clip][arm] = dict(n=len(x), visible_frames=int(visible.sum()), acquisition_failed=False,
                                   mean_target_error_px=float(err.mean()),
                                   p95_target_error_px=float(np.quantile(err, .95, method="inverted_cdf")))
    arm_c, arm_s = arms
    gains = np.array([pair[arm_s]["mean_target_error_px"]-pair[arm_c]["mean_target_error_px"] for pair in rows.values()])
    mean = {arm: float(np.mean([pair[arm]["mean_target_error_px"] for pair in rows.values()])) for arm in arms}
    rng = np.random.default_rng(418790)
    repeats = rng.choice(gains, (9999, len(ids))).mean(axis=1)
    result = dict(task="Secondary descriptive mechanical pointing outcome on each arm's actual PhysX trajectory",
                  unit="native pixels at width 384, target desired at column 250 by both frozen controllers",
                  penalty_missing_frame_or_target_px=loss, source="visible object-ID 3 centroid in sharp reference render at actual exposure center",
                  n_paired_routes=len(ids), mean_target_error_px=mean,
                  paired_s_minus_c_mean_px=float(gains.mean()), paired_s_minus_c_descriptive_percentiles95=np.quantile(repeats, [.025, .975]).tolist(),
                  by_route=rows)
    write_json(root / "actual-steering-error.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
