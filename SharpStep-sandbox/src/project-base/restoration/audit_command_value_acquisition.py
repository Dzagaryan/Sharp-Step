"""Verify frozen provenance, command clocks and usable traces for an enrolled cohort."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_command_clock import audit
from package_command_value import sha256
from replay_command_value import verify_manifest


TERRAIN = {"flat": "flat mesh", "wave": "wave height field", "uneven": "random height field"}


def read(path):
    return json.loads(path.read_text())


def measure(folder, provenance, metadata):
    source = folder / "data/trajectories.npz"
    if (folder / "image-id.txt").read_text().strip() != provenance["sim_image_id"]:
        raise ValueError(f"Unexpected simulator image in {folder.name}")
    if sha256(folder / "inputs.sha256") != provenance["robot_asset_manifest_sha256"]:
        raise ValueError(f"Unexpected robot assets in {folder.name}")
    profiles = Counter(row["profile"] for row in metadata["runs"])
    with np.load(source, allow_pickle=False) as data:
        sample = data["time_s"]
        np.testing.assert_allclose(np.diff(sample), metadata["sample_dt_s"], rtol=0, atol=1e-10)
        shape = (len(metadata["runs"]), len(sample))
        for name, width in (("camera_position_m", 3), ("camera_orientation_wxyz", 4), ("imu", 6)):
            signal = data[name]
            if signal.shape != (*shape, width) or not np.isfinite(signal).all():
                raise ValueError(f"Bad {name} coverage in {folder.name}")
        norms = np.linalg.norm(data["camera_orientation_wxyz"], axis=-1)
        np.testing.assert_allclose(norms, 1, rtol=0, atol=1e-5)
    clock = audit(source)
    return {"seed": metadata["seed"], "recording_folder": folder.name, "terrain": metadata["surface"],
            "rollouts": clock["rollouts"], "profiles": dict(profiles), "samples_per_rollout": len(sample),
            "verified_command_ticks_per_rollout": clock["verified_joint_issues"],
            "verified_maneuver_events": len(clock["maneuver_events"]), "trajectories_sha256": sha256(source),
            "metadata_sha256": sha256(source.with_name("metadata.json"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "recordings", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    verify_manifest(args.freeze)
    plan = read(args.freeze / "plan.json")
    provenance = read(args.freeze / "provenance.json")
    enrollment = {row["seed"]: row["surface"] for row in plan["recordings"]}
    rows = {}
    for path in sorted(args.recordings.glob("exposure-command-value-confirm-*/data/metadata.json")):
        meta = read(path)
        seed = meta["seed"]
        if seed not in enrollment or meta["surface"] != TERRAIN[enrollment[seed]] or seed in rows:
            raise ValueError(f"Unexpected or duplicate raw recording {path.parent.parent.name}")
        rows[seed] = measure(path.parent.parent, provenance, meta)
    if rows.keys() != enrollment.keys():
        raise ValueError(f"Missing planned raw recordings {sorted(enrollment.keys() - rows.keys())}")
    profiles = set(plan["render"]["profiles"])
    result = {"scope": "Raw acquisition only. Verified held-out simulator traces and command availability without scoring restored images.",
              "freeze_manifest_sha256": sha256(args.freeze / "SHA256SUMS"), "seeds": len(rows),
              "terrain_counts": dict(Counter(row["terrain"] for row in rows.values())),
              "uninterrupted_rollouts": sum(row["rollouts"] for row in rows.values()),
              "verified_command_ticks": sum(row["verified_command_ticks_per_rollout"] * row["rollouts"] for row in rows.values()),
              "verified_maneuver_events": sum(row["verified_maneuver_events"] for row in rows.values()),
              "profile_attrition": [{"seed": seed, "missing_profiles": sorted(profiles - row["profiles"].keys())}
                                    for seed, row in rows.items() if profiles - row["profiles"].keys()],
              "recordings": [rows[seed] for seed in sorted(rows)]}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {result['seeds']} raw recordings, {result['uninterrupted_rollouts']} rollouts "
          f"and {result['verified_command_ticks']} command ticks")


if __name__ == "__main__":
    main()
