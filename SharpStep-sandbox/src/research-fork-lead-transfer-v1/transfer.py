"""Apply the original lead diagnostic to all recorded confirmation fork pairs."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

import pilot_evaluate as pilot


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "research-scope-v1"
DEV = HERE.parent / "research-fork-lead-dev-v1"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(name, value):
    path = HERE / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def ratio(count, total):
    return {"count": count, "denominator": total, "fraction": count / total if total else None}


def frame_summary(rows, mult, config, grouped):
    """Reconstruct the exact frame decisions from saved clock offsets and path projections."""
    totals = {}
    half_window = (config["camera"]["exposure_ms"] + config["camera"]["readout_ms"]) / 2
    for name in ("sparse_imu", "sparse_imu_plus_fast_stance"):
        counts = Counter()
        for row in rows:
            detail = row["sensitivity"][mult]
            packet = detail["packet_observer"]
            leads = [packet["imu_10Hz_20ms"]["phase0_lead_ms"]]
            if name == "sparse_imu_plus_fast_stance":
                leads.append(packet["stance_100Hz_5ms"]["phase0_lead_ms"])
            earliest = min((t for t in leads if t is not None), default=np.inf)
            intent_offset = 1000 * (row["modeled_intent_arrival_s"] - row["actual_first_different_issue_s"])
            centers = np.array(row["camera_center_offsets_ms"])
            limit = config["nominal_paired_thresholds"]["exposure_relative_projection_rms_px_width192"] * float(mult)
            material = np.array(row["relative_path_rms_px_at_1m_each_frame"]) >= limit
            counts["total"] += len(material)
            counts["material"] += int(material.sum())
            counts["first_material"] += int(material[0])
            for label, times, ref in (
                ("opening", centers - half_window, "frames_command_before_opening_and_before_packet"),
                ("ready", centers + half_window, "frames_command_before_frame_ready_and_before_packet"),
            ):
                possible = material & (intent_offset <= times + 1e-6) & (times < intent_offset + earliest - 1e-6)
                assert int(possible.sum()) == detail["camera_phase0"][name][ref]
                counts[label] += int(possible.sum())
                counts[label + "_pairs"] += int(possible.any())
                counts[label + "_first"] += int(possible[0])
        assert counts["material"] == grouped["frames_with_projection_effect"]
        totals[name] = {
            label: {
                "all_frames": ratio(counts[label], counts["total"]),
                "affected_frames_only": ratio(counts[label], counts["material"]),
                "pairs_with_any_opportunity": ratio(counts[label + "_pairs"], len(rows)),
                "first_frame_of_pair": ratio(counts[label + "_first"], len(rows)),
                "affected_first_frames_only": ratio(counts[label + "_first"], counts["first_material"]),
            } for label in ("opening", "ready")
        }
    return totals


def main():
    manifest = HERE / "sources.sha256"
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert digest(HERE / name) == expected, name
    assert digest(HERE / "pilot_evaluate.py") == digest(DEV / "evaluate.py")
    assert digest(HERE / "pilot_protocol.json") == digest(DEV / "protocol.json")
    assert (HERE / "recordings").resolve() == (SOURCE / "fork_confirmation_recordings").resolve()
    cfg = json.loads((HERE / "pilot_protocol.json").read_text())
    design = json.loads((SOURCE / "fork_confirmation_design.json").read_text())
    failures = json.loads((SOURCE / "fork_recording_failures.json").read_text())
    allocated = design["pairs"]
    assert len(allocated) == 36 and list(failures) == ["218709"]
    subjects = [spec for spec in allocated if str(spec["seed"]) not in failures]
    expected_paths = {f"exposure-restoration-state-{s['surface']}-{s['seed']}" for s in subjects}
    assert {p.name for p in (HERE / "recordings").iterdir() if p.is_dir()} == expected_paths
    rows = [pilot.compare(s, cfg, HERE) for s in subjects]
    grouped = pilot.aggregate(rows, cfg)
    frame_counts = {mult: frame_summary(rows, mult, cfg, g) for mult, g in grouped.items()}
    metadata = {
        "stage": "Supplementary descriptive transfer of the development mechanism diagnostic",
        "scope": cfg["interpretation"], "time_zero": cfg["body_command_time_zero"],
        "camera_phase": cfg["observer_phase"], "source_manifest_sha256": digest(manifest),
        "original_protocol_sha256": digest(HERE / "pilot_protocol.json"),
        "original_algorithm_sha256": digest(HERE / "pilot_evaluate.py"),
        "assigned": len(allocated), "recorded": len(rows), "excluded": failures,
        "surface_counts": dict(Counter(r["surface"] for r in rows)),
        "maneuver_counts": dict(Counter(r["maneuver"] for r in rows)),
    }
    save("results.json", {**metadata, "aggregate": grouped, "per_fork": rows})
    save("summary.json", {**metadata, "aggregate": grouped, "opportunities": frame_counts})
    print(json.dumps(frame_counts["1.0"], sort_keys=True))


if __name__ == "__main__":
    main()
