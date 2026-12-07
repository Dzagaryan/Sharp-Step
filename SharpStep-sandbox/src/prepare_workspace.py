"""Recreate the directory layout expected by the archived SharpStep experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

SRC = Path(__file__).resolve().parent
REPORTS = SRC.parent / "report"
PROJECT = Path("projects/SharpStep-sandbox")


def restore_notes(stage):
    catalogue = (REPORTS / "experiments.html").read_text(encoding="utf-8")
    payload = re.search(r'<script type="application/json" id="payload">(.*?)</script>', catalogue, re.S)
    for name, _, _, _, body, checksum in json.loads(payload[1])["docs"]:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not path.is_relative_to(PROJECT):
            raise ValueError(f"Unexpected catalogue path: {name}")
        content = body.encode("utf-8")
        if hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError(f"Catalogue checksum mismatch: {name}")
        out = stage / path
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(content)
    for note in (REPORTS / "studies").rglob("*"):
        if note.is_file():
            out = stage / PROJECT / "runs" / note.relative_to(REPORTS / "studies")
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(note, out)


def install_assets(source, target):
    for manifest in sorted(target.glob("*/SHA256SUMS")):
        for line in manifest.read_text().splitlines():
            checksum, name = line.split(maxsplit=1)
            name = name.lstrip("*")
            original = source / manifest.parent.name / name
            if not original.is_file():
                continue  # A separate study may only need one robot.
            with original.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                    raise ValueError(f"Asset checksum mismatch: {original}")
            out = manifest.parent / name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, out)


def prepare(destination, assets):
    if destination.is_relative_to(SRC.parent):
        raise ValueError("Choose a working directory outside the source project.")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"Destination is not empty: {destination}")
    if assets is not None and not assets.is_dir():
        raise ValueError(f"Missing asset directory: {assets}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".sharpstep-") as tmp:
        stage = Path(tmp) / "workspace"
        project = stage / PROJECT
        special = {
            "project-base": project,
            "original-baseline": project.parent / "SharpStep",
            "analysis-tools": stage / "analysis-tools",
            "release-tools": stage / "release-tools",
        }
        for folder in sorted(SRC.iterdir()):
            if folder.is_dir() and not folder.name.startswith(".") and folder.name != "__pycache__":
                out = special.get(folder.name, project / "runs" / folder.name)
                shutil.copytree(folder, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(REPORTS, stage / "exports")
        restore_notes(stage)
        if assets:
            install_assets(assets, project / "assets")
        stage.replace(destination)
    return destination / PROJECT / "runs"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="empty or new directory outside the Git project")
    parser.add_argument("--assets", type=Path, help="external directory containing go2-rough/, go2/ or h1/")
    args = parser.parse_args()
    print(prepare(args.destination.resolve(), args.assets))
