"""Rebuild track contrasts from per-landmark traces using a separate implementation."""
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
report = json.loads((here / "results.json").read_text())
rng = np.random.default_rng(720061)
checks = 0
for subset in ("all", "near4"):
    rows = []
    for route in range(1, 31):
        key = f"{route:03}"
        score = json.loads((here / "scores" / (key + ".json")).read_text())
        with np.load(here / "traces" / (key + ".npz")) as trace:
            depth = trace["initial_depth"]
            use = np.isfinite(depth) if subset == "all" else depth <= 4.
            assert trace["reference_uv"].shape == (12, len(depth), 2)
            if not use.any():
                continue
            values = {}
            for name in score["methods"]:
                err = trace[name + "_error_native"][-1][use].astype("f8")
                err[~np.isfinite(err)] = 4.
                error = np.clip(err, 0., 4.).mean() / 2.
                retention = 100. * np.count_nonzero(trace[name + "_held"][-1][use]) / use.sum()
                np.testing.assert_allclose([error, retention],
                                           [score["methods"][name][subset][k] for k in ("epe", "held_pct")],
                                           rtol=1e-6, atol=1e-7)
                values[name] = np.array([error, retention])
                checks += 2
            rows.append(values)
    draw = rng.integers(len(rows), size=(20000, len(rows)))
    for name in report[subset]:
        if name in ("routes", "landmarks"):
            continue
        data = np.stack([(v["candidate"] - v[name]) * np.array([-1., 1.]) for v in rows])
        av = data[draw].mean(axis=1)
        for axis, metric in enumerate(["epe", "held_pct"]):
            saved = report[subset][name][metric]
            assert abs(data[:, axis].mean() - saved["improvement"]) < 1e-6
            np.testing.assert_allclose(np.quantile(av[:, axis], [.025, .975]), saved["interval"], atol=1e-6)
            checks += 3
(here / "verification.json").write_text(json.dumps({"route_values_and_group_checks": checks, "status": "passed"},
                                                   indent=2) + "\n")
