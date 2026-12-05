"""Describe observed polling boundaries vis-à-vis the immutable payload and its audit."""

import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
result = {}
for case in sorted((root / "cases").iterdir()):
    vis = case / "vision"
    if not (case / "finished.txt").is_file():
        result[case.name] = None
        continue
    frames = json.loads((vis / "camera.json").read_text())["frames"]
    polls = json.loads((vis / "poll-events.json").read_text())["ticks"]
    clock = json.loads((case / "wall-clock.json").read_text())
    with np.load(case / "actual-actions.npz") as a:
        stamps = a["applied_host_monotonic_s"]
    missed = []
    polled = []
    acted = []
    for i, r in enumerate(frames):
        if r["ack_native_s"] is None:
            continue
        k = round(50 * r["ack_native_s"])
        if r["audit_start_wall_s"] <= r["poll_wall_s"] <= r["audit_end_wall_s"]:
            polled.append(i)
        if r["audit_start_wall_s"] <= r["ack_wall_s"] <= r["audit_end_wall_s"]:
            acted.append(i)
        for j in range(max(k - 2, 0), k):
            exit_host = polls[j]["exit_wall_s"]
            earlier_visible = (
                i == 0 or frames[i - 1]["publish_after_wall_s"] < exit_host
            )
            if (
                r["payload_ready_wall_s"]
                <= r["audit_start_wall_s"]
                <= exit_host
                < r["audit_end_wall_s"]
                <= r["publish_before_wall_s"]
                and earlier_visible
            ):
                center = clock["frames"][i]["center_observed_host"]
                missed.append(
                    dict(
                        frame=i,
                        former_slot=j,
                        actual_slot=k,
                        former_age_ms=1000 * (stamps[j] - center),
                        actual_age_ms=1000 * (r["ack_wall_s"] - center),
                    )
                )
    result[case.name] = dict(
        prior_poll_exited_during_nonpublished_audit=missed,
        polled_while_auditing=polled,
        applied_while_auditing=acted,
    )
(root / "queue-diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
