"""Preselect matched wrong-onset command streams independently of image outcomes."""

import argparse
from pathlib import Path
import json

import numpy as np


WINDOW_S = (0.0, .25)
MIN_ONSET_SEPARATION_S = .25


def load_events(recordings, prefix):
    rollouts = []
    for path in sorted(recordings.glob(f"{prefix}*/data/metadata.json")):
        metadata = json.loads(path.read_text())
        if "command_clock" not in metadata:
            continue
        with np.load(path.with_name("trajectories.npz"), allow_pickle=False) as trace:
            issued = trace["body_command_issued_s"]
            commands = trace["body_command_m_s_rad_s"]
        for raw_index, run in enumerate(metadata["runs"]):
            profiles = {}
            for label, issue in run["maneuver_issued_s"].items():
                axis = 2 if label == "turn" else 0
                end = issue + (.6 if label == "turn" else .8)
                lo = np.searchsorted(issued, issue - 1e-10) - 1
                hi = np.searchsorted(issued, end - 1e-10)
                magnitude = float(commands[raw_index, hi, axis] - commands[raw_index, lo, axis])
                profiles[label] = {"issue_s": issue, "command_change": magnitude}
            rollouts.append({"source": path.parent.parent.name, "seed": metadata["seed"], "surface": metadata["surface"],
                             "profile": run["profile"], "raw_index": raw_index, "environment": run["environment_index"],
                             "timing": profiles})
    if not rollouts:
        raise ValueError("No timed rollouts in the supplied recordings")
    return rollouts


def match(rollouts, separation=MIN_ONSET_SEPARATION_S):
    pairs, unavailable = [], []
    for receiver in rollouts:
        for kind, anchor in receiver["timing"].items():
            eligible = []
            for donor in rollouts:
                if (donor is receiver or donor["seed"] != receiver["seed"] or donor["surface"] != receiver["surface"]
                        or donor["profile"] != receiver["profile"] or kind not in donor["timing"]):
                    continue
                alternate = donor["timing"][kind]
                offset = alternate["issue_s"] - anchor["issue_s"]
                compatible_direction = alternate["command_change"] * anchor["command_change"] > 0
                if abs(offset) >= separation and compatible_direction:
                    amplitude_mismatch = abs(alternate["command_change"] - anchor["command_change"])
                    eligible.append((amplitude_mismatch, abs(offset), donor["environment"], donor))
            event = {"receiver": {"source": receiver["source"], "raw_index": receiver["raw_index"]},
                     "seed": receiver["seed"], "surface": receiver["surface"], "profile": receiver["profile"],
                     "maneuver": kind, "issue_s": anchor["issue_s"],
                     "window_s": [anchor["issue_s"] + offset for offset in WINDOW_S]}
            if not eligible:
                unavailable.append(event)
                continue
            donor = min(eligible, key=lambda row: row[:3])[-1]
            event["alternate"] = {"source": donor["source"], "raw_index": donor["raw_index"],
                                  **donor["timing"][kind]}
            pairs.append(event)
    return pairs, unavailable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--source-prefix", default="exposure-restoration-clock-")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--receiver-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rollouts = load_events(args.recordings, args.source_prefix)
    if args.seeds:
        rollouts = [row for row in rollouts if row["seed"] in args.seeds]
        if {row["seed"] for row in rollouts} != set(args.seeds):
            parser.error("At least one selected seed has no timed recording")
    pairs, unavailable = match(rollouts)
    if args.receiver_manifest:
        manifest = json.loads(args.receiver_manifest.read_text())
        receivers = {(row["motion_source"], row["raw_index"]) for row in manifest["clips"]}
        pairs = [item for item in pairs if (item["receiver"]["source"], item["receiver"]["raw_index"]) in receivers]
        unavailable = [item for item in unavailable
                       if (item["receiver"]["source"], item["receiver"]["raw_index"]) in receivers]
    spec = {"scope": "Event matching uses controller traces only. Donors share the seed cluster, terrain and maneuver profile.",
            "window_relative_to_issue_s": list(WINDOW_S), "minimum_onset_separation_s": MIN_ONSET_SEPARATION_S,
            "total_events": len(pairs) + len(unavailable), "pairs": pairs, "without_eligible_donor": unavailable}
    args.output.write_text(json.dumps(spec, indent=2) + "\n")
    print(f"{len(pairs)} paired events, {len(unavailable)} without a matching wrong-onset command")


if __name__ == "__main__":
    main()
