"""Verify release inventory and replay the statistics and report from extracted core archives."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from audit_restoration_timing import audit as audit_timing
from package_command_value import ROOT, sha256
from replay_command_value import verify_manifest


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(release, check_hashes):
    table = read(release / "archives.json")
    expected = {item["file"]: item["sha256"] for item in table}
    names = {path.name for path in release.glob("*.zip")}
    checksum_rows = [line.split("  ", 1) for line in (release / "SHA256SUMS").read_text().splitlines()]
    require(len(expected) == len(checksum_rows) == len(table) and names == set(expected)
            and expected == {name: digest for digest, name in checksum_rows}, "Volume list and checksums disagree")
    members = set()
    for item in table:
        path = release / item["file"]
        require(path.stat().st_size == item["bytes"], f"Unexpected archive size: {path.name}")
        if check_hashes:
            require(sha256(path) == item["sha256"], f"Unexpected archive SHA-256: {path.name}")
        with ZipFile(path) as archive:
            files = set(archive.namelist())
            for name in files:
                parts = PurePosixPath(name).parts
                require(parts and parts[0] == ROOT and not {"..", "."}.intersection(name.split("/"))
                        and "\\" not in name, f"Unsafe archive member: {name}")
            checksum = f"{ROOT}/checksums/{path.stem}.sha256"
            require(len(files) == len(archive.namelist()) == 1 + len(item["members"])
                    and files == {*item["members"], checksum}, f"Archive inventory differs: {path.name}")
            require(files.isdisjoint(members), f"Archive members overlap: {path.name}")
            members.update(files)
    return members, len(table)


def check_frames(root, members, prefix):
    folder = root / prefix
    manifest = read(folder / "manifest.json")
    clips = {f"{ROOT}/{prefix}/{row['clip']}" for row in manifest["clips"]}
    volumes = {name for name in members if name.startswith(f"{ROOT}/{prefix}/") and name.endswith(".npz")}
    require(clips == volumes and len(clips) == len(manifest["clips"]), f"Data volumes disagree with {prefix}/manifest.json")
    return len(clips), sum(row["frames"] for row in manifest["clips"])


def check_documents(root, paths):
    for name in paths:
        path = root / name
        require(path.is_file() and path.stat().st_size > 0, f"Missing published document: {name}")
    for name in (path for path in paths if path.endswith("report.txt")):
        report = (root / name).read_text()
        require(re.search(r"[A-Za-z]{5}", report) and re.search(r"[А-Яа-яЁё]{5}", report), f"Missing translation: {name}")


def check_download_index(release):
    index = (release / "DOWNLOADS.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+\.zip)\)", index)
    expected = [row["file"] for row in read(release / "archives.json")]
    require(links == expected and "](SHA256SUMS)" in index, "Download links do not match the verified archive inventory")


def replay_nominal(root, scratch):
    verify_manifest(root / "freeze")
    verify_manifest(root / "scoring-amendment")
    frontier, study, coverage = (read(root / "results" / name) for name in
                                 ("frontier-corrected.json", "study-summary.json", "reference-coverage.json"))
    raw = read(root / "results/adaptive-wait.json")
    planned = sorted(row["seed"] for row in read(root / "freeze/plan.json")["recordings"])
    counts = Counter({seed: 0 for seed in planned})
    for row in raw["modes"]["kinematic_sensor_residual"]["clips"]:
        counts[row["seed"]] += sum(item["sharp_trackable"] for event, windows in row["tracks"].items()
                                   if event != "steady" for item in windows)
    require(study["primary_sharp_trackable_points_by_seed"] == {str(seed): count for seed, count in counts.items()}
            and coverage["completed_seeds"] == planned, "Released primary tracking coverage differs from raw data")
    missing = sorted(seed for seed, count in counts.items() if not count)
    if missing:
        require(frontier["status"] == "primary_tracking_coverage_incomplete" and frontier["missing_seeds"] == missing,
                "The released decision violates the frozen coverage rule")
        return {"seed_count": len(planned), "missing_primary_seeds": missing, "decision": frontier["status"]}
    output = scratch / "replayed-nominal.json"
    subprocess.run([sys.executable, "-B", "analysis/replay_command_value.py", "--freeze", "freeze", "--output", str(output),
                    "decision", "--measurements", "results/adaptive-wait.json", "--manifest", "dataset/manifest.json",
                    "--scoring-amendment", "scoring-amendment"], cwd=root, check=True)
    reproduced = read(output)
    require(reproduced == frontier and reproduced["seeds"] == planned, "The extracted nominal decision did not replay")
    return {"seed_count": len(planned), "decision": "reproduced", "latency_outcome": study["latency_outcome"],
            "tracking_outcome": study["same_wait_tracking_outcome"]}


def replay_secondary(root, scratch):
    results = root / "results"
    reproduced = scratch / "replayed-results"
    reproduced.mkdir()
    plan = read(root / "freeze/plan.json")
    commands = (
        ("intervention-summary.json", "summarize_command_interventions.py", ["--metrics", "results/joint-controls.json"]),
        ("stress-summary.json", "summarize_command_interventions.py", ["--metrics", "results/secondary.json"]),
        ("onset-information-summary.json", "summarize_onset_information.py",
         ["--metrics", "results/joint-controls.json", "--clock", "results/onset-command-availability.json",
          "--case", plan["primary_cases"][0]]),
    )
    for name, script, arguments in commands:
        output = reproduced / name
        subprocess.run([sys.executable, "-B", f"analysis/{script}", *arguments, "--output", str(output)], cwd=root, check=True)
        require(read(output) == read(results / name), f"The extracted {name} did not replay")

    stress_cases = list(read(reproduced / "stress-summary.json")["cases"])
    require(stress_cases == [row["case"] for row in plan["secondary_cases"]], "The release lacks a frozen stress case")
    study = read(results / "study-summary.json")
    onset = read(reproduced / "onset-information-summary.json")["outcomes"]
    require(study["onset_information_near_geometry"] == {key: value["near_geometry_px"] for key, value in onset.items()},
            "The released study summary disagrees with the replayed onset analysis")
    image_headroom = reproduced / "image-headroom.json"
    subprocess.run([sys.executable, "-B", "analysis/summarize_command_interventions.py", "--image-headroom", "--metrics",
                    "results/headroom.json", "--output", str(image_headroom)], cwd=root, check=True)
    require(read(image_headroom) == study["oracle_image_paired_gains"], "The extracted image-headroom summary did not replay")
    for name in ("study-summary.json", "frontier-corrected.json"):
        (reproduced / name).symlink_to(results / name)

    documents = scratch / "replayed-documents"
    subprocess.run([sys.executable, "-B", "analysis/write_command_value_report.py", "--results", str(reproduced),
                    "--transfer", "transfer", "--grandtour", "development/external/grandtour-motion-replay.json",
                    "--output", str(documents)], cwd=root, check=True)
    for name in ("report.txt", "results.generated.tex", "abstract-result.generated.tex"):
        require((documents / name).read_bytes() == (root / name).read_bytes(), f"The extracted {name} did not regenerate")
    return {"stress_cases": stress_cases, "onset_events": read(reproduced / "onset-information-summary.json")["maneuver_events"],
            "command_interventions_reproduced": True, "oracle_image_headroom_reproduced": True,
            "bilingual_report_and_manuscript_tables_reproduced": True}


def verify(nominal, optical, scratch, check_hashes):
    members, nominal_volumes = inventory(nominal, check_hashes)
    with ZipFile(nominal / f"{ROOT}-core.zip") as archive:
        archive.extractall(scratch)
    root = scratch / ROOT
    check_documents(root, ("README.txt", "report.txt", "results.generated.tex", "abstract-result.generated.tex",
                           "analysis/command_value_manuscript.tex"))
    clips, frames = check_frames(root, members, "dataset")
    summary = read(root / "results/study-summary.json")
    require((clips, frames) == (summary["clips"], summary["matched_frame_sets"]), "Nominal frame counts differ from the report")
    figure = "primary-tracking-coverage" if summary["primary_missing_tracking_seeds"] else "quality-latency"
    check_documents(root, tuple(f"figures/{figure}.{suffix}" for suffix in ("png", "pdf")))
    result = {"verified_archive_hashes": check_hashes, "nominal": {"volumes": nominal_volumes, "clips": clips, "frames": frames,
                                                                  **replay_nominal(root, scratch)}}
    if "verified_fixed_wait_frame_timings" in summary:
        plan = read(root / "freeze/plan.json")
        ledger = read(root / "results/latency-covered.json")
        timing = audit_timing(ledger, read(root / "dataset/manifest.json"), plan["primary_cases"], "confirmation", "covered")
        saved = read(root / "results/timing-audit.json")
        verified_count = timing["frame_timings_checked"]
        require(verified_count == saved["frame_timings_checked"] == summary["verified_fixed_wait_frame_timings"],
                "The extracted fixed-wait timing count differs from the original audit")
        result["nominal"]["verified_fixed_wait_frame_timings"] = verified_count
    if summary.get("evidence_verified"):
        check_download_index(nominal)
        result["nominal"]["secondary_replay"] = replay_secondary(root, scratch)
    if optical:
        optical_members, optical_volumes = inventory(optical, check_hashes)
        check_download_index(optical)
        require(optical_members.isdisjoint(members), "The companion archive overwrites members of the nominal release")
        with ZipFile(optical / f"{ROOT}-optical-core.zip") as archive:
            archive.extractall(scratch)
        check_documents(root, ("optical/report.txt", "optical/results.generated.tex", "optical/figures/optical-headroom.pdf",
                               "optical/figures/optical-headroom.png"))
        plan = read(root / "optical/plan.json")
        require(plan["original_manifest_sha256"] == sha256(root / "freeze/SHA256SUMS"), "The optical release uses a different nominal freeze")
        clips, frames = check_frames(root, optical_members, "optical/dataset")
        recorded = read(root / "optical/result.json")
        require((clips, frames) == (recorded["clips"], recorded["frames"]), "Optical frame counts differ from the report")
        output = scratch / "replayed-optical.json"
        subprocess.run([sys.executable, "-B", "optical/replay_optical_headroom.py", "--experiment", "optical", "--output", str(output)],
                       cwd=root, env=os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}, check=True)
        timing = audit_timing(read(root / "optical/timing.json"), read(root / "optical/dataset/manifest.json"),
                              [plan["nominal_case"]], "confirmation", "covered")
        require(timing == read(root / "optical/timing-audit.json") and timing["frame_timings_checked"] == 2 * frames,
                "The extracted optical timing ledger differs from the checked measurement")
        result["optical"] = {"volumes": optical_volumes, "clips": clips, "frames": frames, "decision": read(output),
                             "verified_frame_timings": timing["frame_timings_checked"]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nominal", type=Path, required=True)
    parser.add_argument("--optical", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-volume-hashes", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="release-replay-", dir=args.output.parent.resolve()) as folder:
        receipt = verify(args.nominal, args.optical, Path(folder), args.check_volume_hashes)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
