"""Independently invert the per-tick release rule and compare observed official scores."""
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
SOURCES = {"original": RUNS / "north-star-wide-adc-servo-integration-dev-v1",
           "material": RUNS / "north-star-wide-adc-phase-live-dev-v1"}


def read(path):
    return json.loads(path.read_text())


def main():
    result = read(HERE / "results.json")
    for rel, expected in result["input_sha256"].items():
        assert hashlib.sha256((RUNS / rel).read_bytes()).hexdigest() == expected
    checked, complete_ticks, scheduled = 0, 0, 0
    for row in result["rows"]:
        source = SOURCES[row["cohort"]]
        path = source / "cases" / row["case"]
        events = read(path / "events.json")
        acts, frames = events["acts"], events["frames"]
        n = len(frames)
        with np.load(path / "wall-clock.npz") as clock:
            t, host, epoch = clock["time_s"], clock["host_s"], float(clock["epoch"])
        centers = (np.arange(n) + 0.5) / 30
        polls = np.array([a["poll_host"] for a in acts])
        act_sim = np.array([a["sim"] for a in acts])
        assert np.all(np.diff(polls) > 0) and np.all(np.diff(act_sim) > 0)
        scheduled += 60
        complete_ticks += len(acts)
        by_variant = {name: np.array([f[key] for f in frames]) for name,key in
                      (("ready","ready_host"),("filtered","filter_host"),("radiance","rendered_host"))}
        by_variant["physics"] = np.interp([f["closed_native_s"] for f in frames], t, host)
        for name,key in (("raw8","tone_ready_s"),("adc14","adc_ready_s")):
            by_variant[name] = np.array([f["noise"][key] for f in frames])
        for dt in (0.5, 1, 2, 4):
            by_variant[f"raw8_save_{dt}"] = np.maximum(by_variant["ready"] - dt / 1000,
                                                        by_variant["raw8"])
        official = read(source / "cases-scores" / (row["case"] + ".json"))
        recorded = row["variants"]["actual"]["p95_ms"]["scheduled"]
        if recorded is None:
            assert official["common_p95"] == np.inf
        else:
            np.testing.assert_allclose(official["common_p95"], recorded, atol=1e-9, rtol=0)
        for name, ready in by_variant.items():
            first = np.maximum(np.searchsorted(polls, np.maximum(ready, epoch + centers)),
                               np.searchsorted(act_sim, centers - 1e-10))
            ticks = np.maximum.accumulate(first)
            assert np.max(ticks) < len(acts)
            if name == "ready":
                for k,a in enumerate(acts):
                    assert np.flatnonzero(ticks == k).tolist() == a["released"]
            age = (np.array([acts[k]["applied_host"] for k in ticks]) - epoch - centers) * 1000
            age[:-1][ticks[:-1] == ticks[1:]] = np.inf
            expected = row["variants"][name]["p95_ms"]["scheduled"]
            actual = np.quantile(age[:60], .95, method="higher")
            if expected is None:
                assert actual == np.inf
            else:
                np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
            checked += 1
    out = dict(cases=len(result["rows"]), actual_motor_polls=complete_ticks, primary_frames=scheduled,
               actual_official_case_p95_matches=len(result["rows"]), variant_case_p95_matches=checked,
               input_files=len(result["input_sha256"]))
    (HERE / "verification.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
