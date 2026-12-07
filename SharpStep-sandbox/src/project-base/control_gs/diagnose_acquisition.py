"""Locate short-maneuver deadline misses on the registered host timeline."""
import json
from pathlib import Path

import numpy as np
from render import write_json


def load(path):
    return json.loads(path.read_text())


def main():
    runs = Path(__file__).resolve().parents[1] / "runs"
    wall = runs / "north-star-wall-clock-v1"
    folded = load(wall / "tiles-parallel-action-deadlines.json")["by_arm"]
    phases = load(runs / "north-star-action-clock-v1/design.json")["classes"]
    limits = load(runs / "north-star-action-clock-v1/challenge-results.json")["classes"]
    result = {}
    for arm, report in folded.items():
        rows = []
        for route in report["routes"]:
            folder = wall / "photon-tiles-parallel" / (route["clip"] + "-" + arm) / "vision"
            host = load(folder / "wall-clock.json")
            stages = load(folder / "photon-stages.json")["frames"]
            actor = load(folder / "controller.json")["rows"]
            epoch = host["epoch_monotonic_s"]
            for i, (f, stage, actuator) in enumerate(zip(host["frames"], stages, actor, strict=True)):
                phase = next(k for k, spec in phases.items() if spec["range"][0] <= i <= spec["range"][1])
                center = f["sim_center_s"]
                due = center + limits[phase]["verified_age_ms"] / 1000
                stamp = stage["wall_target_ready"] - epoch
                assert f["frame_id"] == stage["frame_id"] == actuator["frame_id"] == i
                rows.append({"i": i, "phase": phase, "ready_by_deadline": stamp <= due + 1e-8,
                             "native_tick_by_deadline": actuator["used_s"] is not None and actuator["used_s"] <= due + 1e-8,
                             "applied_by_deadline": f["host_used_s"] is not None and f["host_used_s"] <= due + 1e-8,
                             "host_extra_ms": None if f["host_used_s"] is None else (f["host_used_s"] - actuator["used_s"]) * 1000})
        def counts(group):
            return {"n": len(group), **{k: sum(r[k] for r in group) for k in ("ready_by_deadline", "native_tick_by_deadline", "applied_by_deadline")}}
        profile = {key: counts([r for r in rows if r["phase"] == key]) for key in phases}
        initial = [r for r in rows if r["phase"] == "initial acquisition"]
        extra = [r["host_extra_ms"] for r in initial if r["host_extra_ms"] is not None]
        result[arm] = {"phases": profile, "acquisition_by_frame": {i: counts([r for r in initial if r["i"] == i]) for i in range(6)},
                       "host_stamp_minus_nominal_used_tick_ms_median_acquisition": float(np.median(extra))}
        assert sum(v["applied_by_deadline"] for v in profile.values()) == report["by_nominal_host_deadline"]
    write_json(wall / "tile-action-phases.json", {"source": "Every planned host-timeline frame from 12 previously fixed routes. Readiness is full restored RGB with target detection, before materialized actuator use.", "arms": result})


if __name__ == "__main__":
    main()
