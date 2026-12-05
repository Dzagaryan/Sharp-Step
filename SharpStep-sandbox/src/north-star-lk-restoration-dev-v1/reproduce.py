"""Rebuild patches, train both models and verify their complete held-out outputs in a temporary project."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
project = root.parents[1]
py = os.environ.get("SHARPSTEP_ANALYSIS_PYTHON", "/home/robotics/controlr-rsi-repro/venv/bin/python")
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2")
for manifest in ("registered.sha256","training-code.sha256","scoring-code.sha256","fit.sha256","timing-registration.sha256",
                 "timing-code.sha256","archive-inputs.sha256","completed.sha256"):
    subprocess.run(["sha256sum","--quiet","-c",manifest],cwd=root,check=True)
with tempfile.TemporaryDirectory(prefix="sharpstep-lk-reproduction-") as scratch:
    place = Path(scratch)/"project"
    derived = place/"runs"/root.name
    derived.mkdir(parents=True)
    for item in project.iterdir():
        if item.name not in ("runs",".git"):
            (place/item.name).symlink_to(item)
    for name in ("north-star-window-train-v1","north-star-window-policy-v1","north-star-window-optics-v1"):
        (place/"runs"/name).symlink_to(project/"runs"/name)
    for name in ("prepare.py","fit.py","model.py","evaluate.py","report.py","timings.json"):
        shutil.copy2(root/name,derived/name)
    for name in ("prepare.py","fit.py","evaluate.py","report.py"):
        subprocess.run(["taskset","-c","24,25",py,name],cwd=derived,env=env,check=True)
    def digest(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()
    for name in ("train-sources.json","color.npz","lk.npz","color-fit.json","lk-fit.json","results.json","README.md"):
        assert digest(root/name)==digest(derived/name),name
print("Both fits, all per-frame output digests, 36 track windows and report reproduced exactly.")
