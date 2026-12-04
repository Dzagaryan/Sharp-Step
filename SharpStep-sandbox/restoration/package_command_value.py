"""Package the verified command-value study as one core ZIP and lossless data volumes."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
import zipfile

from replay_command_value import verify_manifest


ROOT = "SharpStep-Go2-command-value"
CONFIRMATION_OUTPUTS = ("adaptive-wait.json", "causal-audit.json", "dataset-audit.json", "event-pairs.json",
                        "frontier-corrected.json", "headroom.json", "joint-controls.json", "latency-covered.json", "reference-coverage.json",
                        "onset-command-availability.json", "onset-information-summary.json", "secondary.json", "study-summary.json", "timing-audit.json",
                        "intervention-summary.json", "stress-summary.json")
ANALYSIS_FILES = ("audit_command_availability.py", "audit_command_value_acquisition.py", "audit_command_value_release.py",
                  "audit_causal_replay.py", "audit_rendered_tracking_coverage.py", "audit_restoration_timing.py",
                  "command_value_manuscript.tex", "command_value_related_work.md",
                  "finalize_command_value.py", "mitsuba_realism.py", "package_command_value.py", "plot_command_value.py",
                  "render_restoration_example.py", "replay_command_value.py", "resume_command_value_confirmation.py", "summarize_command_interventions.py",
                  "summarize_interleaved_timing.py", "summarize_onset_information.py",
                  "run_command_value_confirmation.sh", "write_command_value_report.py")
EXTERNAL_SOURCE = ("grandtour_read.py", "grandtour_exposure.py", "grandtour_exposure_protocol.json",
                   "evaluate_exposure.py", "exposure_novelty.py", "octosense_read.py", "octosense_replay.py",
                   "score_capture_tracks.py")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def member(path):
    name = PurePosixPath(path)
    if name.is_absolute() or ".." in name.parts or "\\" in str(name):
        raise ValueError(f"Unsafe release path: {path}")
    return str(PurePosixPath(ROOT) / name)


def read(path):
    return json.loads(path.read_text())


def add_tree(entries, source, folder):
    if not source.is_dir():
        raise FileNotFoundError(source)
    entries.extend((path, member(PurePosixPath(folder) / path.relative_to(source).as_posix()))
                   for path in sorted(source.rglob("*")) if path.is_file() and "__pycache__" not in path.parts)


def add_files(entries, source, folder, names):
    entries.extend((source / name, member(PurePosixPath(folder) / name)) for name in names)


def add_recordings(entries, raw_root, folders):
    for name in sorted(set(folders)):
        if Path(name).name != name:
            raise ValueError(f"Invalid recording path: {name}")
        add_files(entries, raw_root / name, f"recordings/{name}",
                  ("data/metadata.json", "data/trajectories.npz", "image-id.txt", "inputs.sha256"))


def shard(entries, limit):
    group = []
    size = 0
    for entry in entries:
        weight = entry[0].stat().st_size
        if group and size + weight > limit:
            yield group
            group, size = [], 0
        group.append(entry)
        size += weight
    if group:
        yield group


def archive_receipt(path, names):
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path), "members": names}


def verify_archive(path, names, source_hashes):
    checksums = member(f"checksums/{path.stem.removesuffix('.zip')}.sha256")
    with zipfile.ZipFile(path) as archive:
        declared = {name: digest for row in archive.read(checksums).decode().splitlines()
                    for digest, name in [row.split("  ", 1)]}
        if len(archive.namelist()) != len(names) + 1 or set(archive.namelist()) != {*names, checksums}:
            raise ValueError(f"Archive content list differs from the source plan: {path.name}")
        if declared != {name.removeprefix(ROOT + "/"): digest for name, digest in source_hashes.items()}:
            raise ValueError(f"Archive checksums differ from the source data: {path.name}")
        for name, expected in source_hashes.items():
            with archive.open(name) as extracted:
                if hashlib.file_digest(extracted, "sha256").hexdigest() != expected:
                    raise ValueError(f"Archived content differs from verified source: {name}")


def write_archive(path, entries, resume=False, staged=None):
    """Check the extracted contents against input hashes before publishing a volume."""
    names = [name for _, name in entries]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate members in {path.name}")
    temporary = path.with_suffix(".zip.partial")
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        verify_archive(path, names, {name: sha256(origin) for origin, name in entries})
        print(f"Reused verified {path.name} ({len(entries)} files)", flush=True)
        return archive_receipt(path, names)
    if staged is not None:
        verify_archive(staged, names, {name: sha256(origin) for origin, name in entries})
        path.hardlink_to(staged)
        print(f"Published verified prebuilt {path.name} ({len(entries)} files)", flush=True)
        return archive_receipt(path, names)
    if resume and temporary.exists():
        index = 1
        while temporary.with_suffix(f".partial-{index}").exists():
            index += 1
        temporary.rename(temporary.with_suffix(f".partial-{index}"))
    source_hashes = {}
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for origin, name in entries:
            source_hash = hashlib.sha256()
            with origin.open("rb") as source, archive.open(name, "w", force_zip64=True) as dest:
                while data := source.read(4 * 1024 * 1024):
                    source_hash.update(data)
                    dest.write(data)
            source_hashes[name] = source_hash.hexdigest()
        checksum_entry = zipfile.ZipInfo(member(f"checksums/{path.stem}.sha256"))
        archive.writestr(checksum_entry, "".join(f"{digest}  {name.removeprefix(ROOT + '/')}\n"
                                                 for name, digest in source_hashes.items()),
                         compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
    verify_archive(temporary, names, source_hashes)
    temporary.rename(path)
    print(f"Verified {path.name} ({len(entries)} files)", flush=True)
    return archive_receipt(path, names)


def make_archives(output, jobs, workers, resume=False, staged_dir=None):
    output.mkdir(exist_ok=resume)
    with (output / ".archive-build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        expected = {f"{ROOT}-{label}.zip" for label, _ in jobs}
        if len(expected) != len(jobs) or any(path.name not in expected for path in output.glob("*.zip")):
            raise ValueError("The delivery folder has volumes outside this archive plan")
        staged_receipts = {}
        if (staged_dir is not None and (staged_dir / "SHA256SUMS").is_file()
                and (staged_dir / "archives.json").is_file() and output.stat().st_dev == staged_dir.stat().st_dev):
            staged_receipts = {row["file"]: row for row in read(staged_dir / "archives.json")}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = []
            for label, entries in jobs:
                filename = f"{ROOT}-{label}.zip"
                candidate = None
                if filename in staged_receipts and staged_receipts[filename]["members"] == [member_name for _, member_name in entries]:
                    candidate = staged_dir / filename
                tasks.append(pool.submit(write_archive, output / filename, entries, resume, candidate))
            archives = [job.result() for job in tasks]
        for filename, contents in (("archives.json", json.dumps(archives, indent=2) + "\n"),
                                   ("SHA256SUMS", "".join(f"{item['sha256']}  {item['file']}\n" for item in archives))):
            staged = output / (filename + ".partial")
            staged.write_text(contents)
            staged.replace(output / filename)
    return archives


def write_download_index(output, archives, manifest, optical=False):
    protocol = manifest["protocol"]
    clips = manifest["clips"]
    runs = len({clip["seed"] for clip in clips})
    count = len(archives) - 1
    exposure, readout = protocol["exposure_ms"], protocol["readout_ms"]
    total = sum(row["bytes"] for row in archives) / 10**9
    title = "Longer-shutter companion / Тест с более длинной выдержкой" if optical else "Nominal study / Основное исследование"
    lines = [f"# SharpStep Go2 · {title}", "",
             f"The core ZIP contains the report, code and saved results for this study. Download all {count} data volumes "
             f"for {len(clips)} lossless clips from {runs} runs. Exposure is {exposure} ms and readout is {readout} ms. "
             f"Total download size is {total:.2f} GB. Extract the archives into a common parent folder.", "",
             f"Основной ZIP содержит отчёт, код и результаты исследования. Во всех {count} томах с данными "
             f"находятся {len(clips)} клипов без потерь из {runs} прогонов. Выдержка — {exposure} мс, считывание — {readout} мс. "
             f"Общий размер — {total:.2f} ГБ. Распакуйте архивы в одну папку.", "",
             "[SHA-256 checksums / Контрольные суммы SHA-256](SHA256SUMS)", "",
             "| Download / Скачать | Contents / Содержимое | GB / ГБ |", "|---|---|---:|"]
    for index, row in enumerate(archives):
        name = row["file"]
        content = "Core / Основной архив" if index == 0 else f"{len(row['members'])} clips / клипов"
        lines.append(f"| [{name}]({name}) | {content} | {row['bytes'] / 10**9:.2f} |")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as temporary:
        temporary.write("\n".join(lines) + "\n")
    Path(temporary.name).replace(output / "DOWNLOADS.md")


def dataset_jobs(manifest, dataset, volume_bytes):
    groups = defaultdict(list)
    terrains = {"flat mesh": "flat", "wave height field": "wave", "random height field": "uneven"}
    for clip in manifest["clips"]:
        label = f"{clip['scene']}-{terrains[clip['surface']]}"
        groups[label].append((dataset / clip["clip"], member("dataset/" + clip["clip"])))
    return [(f"{label}-{number:02d}", volume) for label, entries in sorted(groups.items())
            for number, volume in enumerate(shard(entries, volume_bytes), 1)]


def plan_volumes(args):
    result = args.trial / "results"
    summary = read(result / "study-summary.json")
    if not summary["evidence_verified"]:
        raise ValueError("Complete the study audit before packaging")
    verify_manifest(args.trial / "freeze")
    verify_manifest(args.trial / "scoring-amendment")
    for name, setting in read(args.trial / "freeze/provenance.json")["development_artifacts"].items():
        if sha256(args.calibration / name) != setting:
            raise ValueError(f"Calibration evidence changed after freeze: {name}")
    core = []
    add_tree(core, args.trial / "freeze", "freeze")
    add_tree(core, args.trial / "scoring-amendment", "scoring-amendment")
    add_files(core, result, "results", CONFIRMATION_OUTPUTS)
    add_files(core, result, "results", tuple(path.name for path in sorted(result.glob("clock-*.json"))))
    add_files(core, result, "results", ("gpu-platform.csv",))
    add_tree(core, result / "figures", "figures")
    add_files(core, args.trial, "logs", ("record.log", "evaluation.log"))
    add_files(core, args.trial, "results", ("acquisition-audit.json",))
    if (args.trial / "release-checks").is_dir():
        add_tree(core, args.trial / "release-checks", "reproducibility")
    timing = args.trial / "timing-sensitivity"
    if timing.is_dir():
        add_files(core, timing, "timing-sensitivity", ("plan.json", "plan.sha256", "implementation.sha256",
                                                       "check_interleaved_timing.py"))
    recovery = args.trial / "recovery"
    if (recovery / "container-name-recovery.json").is_file():
        add_files(core, recovery, "logs", ("container-name-recovery.json", "container-name-startup-error.log"))
    add_files(core, args.documents, ".", ("README.txt", "report.txt", "results.generated.tex",
                                         "abstract-result.generated.tex"))
    add_files(core, args.source, "analysis", ANALYSIS_FILES)
    add_files(core, args.calibration, "development/calibration", ("adaptive-wait.json", "component-controls.json",
              "frontier.json", "latency.json", "near-stationary-failure.json", "portable-amended-frontier.json",
              "render.json", "track-endpoints.json"))
    add_files(core, args.calibration / "dataset", "development/calibration", ("manifest.json",))
    add_files(core, args.training, "development/training", ("render.json", "train.log"))
    add_files(core, args.training / "models", "development/training", ("metrics.json",))
    add_files(core, args.training / "dataset", "development/training", ("manifest.json",))
    add_files(core, args.motion_training / "dataset", "development/motion-training", ("manifest.json",))
    add_files(core, args.training_audit, "development/training", ("original-cadence-comparison.json",
              "original-cadence.log", "image-training-comparison.json", "image-refit.log"))
    add_files(core, args.headroom, "development/headroom", ("pilot-summary.json", "oracle-192x108.json",
              "oracle-384x216.json", "tracks-onsets-192x108.json", "tracks-onsets-384x216.json"))
    add_files(core, args.external, "development/external", ("grandtour-motion-replay.json", "causal-stance-audit.json"))
    add_files(core, args.command_clock, "development/external", ("grandtour-command-clock.json",))
    add_files(core, args.source.parent, "development/external/source", EXTERNAL_SOURCE)
    add_files(core, args.transfer, "transfer", ("causal-audit.json", "cpu-restore-check.json", "dataset-audit.json",
              "event-pairs.json", "headroom.json", "interventions.json", "latency.json", "paired-summary.json"))
    add_tree(core, args.transfer / "dataset", "transfer/dataset")
    add_files(core, result / "dataset", "dataset", ("manifest.json",))
    manifest = read(result / "dataset/manifest.json")
    transfer = read(args.transfer / "dataset/manifest.json")
    training = read(args.training / "dataset/manifest.json")
    motion_training = read(args.motion_training / "dataset/manifest.json")
    development = read(args.calibration / "dataset/manifest.json")
    add_recordings(core, args.recordings, (clip["motion_source"] for data in (manifest, transfer, training, motion_training, development)
                                         for clip in data["clips"]))
    jobs = [("core", core), *dataset_jobs(manifest, result / "dataset", args.volume_bytes)]
    for _, entries in jobs:
        for path, _ in entries:
            if not path.is_file():
                raise FileNotFoundError(path)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trial", "source", "recordings", "documents", "calibration", "training", "motion-training",
                 "training-audit", "headroom", "external", "command-clock", "transfer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--volume-bytes", type=int, default=4_000_000_000,
                        help="Maximum uncompressed data per volume, except large individual files")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="Verify and reuse completed archive volumes")
    args = parser.parse_args()
    if min(args.workers, args.volume_bytes) < 1:
        parser.error("Archive workers and volume size must be positive")
    jobs = plan_volumes(args)
    archives = make_archives(args.output, jobs, args.workers, args.resume, staged_dir=args.trial / "dataset-stage")
    write_download_index(args.output, archives, read(args.trial / "results/dataset/manifest.json"))


if __name__ == "__main__":
    main()
