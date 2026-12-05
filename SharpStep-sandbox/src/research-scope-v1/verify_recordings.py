"""Account for every preregistered seed before image scoring, including documented attrition."""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    folder = args.folder
    design_path = folder / "fork_confirmation_design.json"
    design = read(design_path)
    exclude_path = folder / "fork_recording_failures.json"
    exclusions = read(exclude_path) if exclude_path.exists() else {}
    eligible, audits = [], []
    for pair in design["pairs"]:
        key = str(pair["seed"])
        data = folder / "fork_confirmation_recordings" / f"exposure-restoration-state-{pair['surface']}-{key}"
        if key in exclusions:
            if data.exists():
                raise ValueError(f"{key} both included and excluded")
            if not exclusions[key].get("reason"):
                raise ValueError(f"{key} needs a documented recording failure")
            for index, expected in enumerate(exclusions[key]["verified_log_sha256"], start=1):
                log = folder / "fork_failure_evidence" / f"{key}-attempt-{index}.log"
                if digest(log) != expected:
                    raise ValueError(f"Failure log differs from the documented attempt: {log.name}")
            continue
        for line in (data / "SHA256SUMS").read_text().splitlines():
            expected, path = line.split(maxsplit=1)
            if digest(data / path) != expected:
                raise ValueError(f"Recording failed hash check: {key}/{path}")
        audit = read(data / "audit.json")
        metadata = read(data / "data/metadata.json")
        if metadata["provenance"]["design_sha256"] != digest(design_path):
            raise ValueError(f"Seed {key} was not produced by the locked plan")
        if any(v != 0 for v in audit["prefix_max_absolute_difference"].values()):
            raise ValueError(f"Pair {key} did not share the full measured prefix")
        eligible.append(pair)
        audits.append(audit)
    if {p["seed"] for p in eligible} | {int(n) for n in exclusions} != {p["seed"] for p in design["pairs"]}:
        raise ValueError("Mismatch in enrolled seeds")
    primary = design | {"pairs": eligible, "original_design_sha256": digest(design_path),
                        "excluded_before_scoring": exclusions}
    (folder / "fork_quality_eligible.json").write_text(json.dumps(primary, indent=2, ensure_ascii=False) + "\n")
    (folder / "fork_recording_audit.json").write_text(json.dumps(
        {"planned_pairs": len(design["pairs"]), "completed_pairs": len(audits), "exclusions": exclusions,
         "checksums_verified": True, "per_seed": audits}, indent=2, ensure_ascii=False) + "\n")
    print(f"Verified {len(audits)}/{len(design['pairs'])} complete paired recordings")


if __name__ == "__main__":
    main()
