"""Recreate the earlier gyro/ridge control used to score the December trajectory study."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

RUNS = Path(__file__).resolve().parent.parent


def clips(folder):
    return json.loads((folder / "design.json").read_text())["clips"]


def prepare():
    ridge = RUNS / "sharpstep-campaign-20261128/fast-imu"
    if (ridge / "weights.npz").is_file():
        return
    corpus = RUNS / "go2-gs-corpus-v1"
    turns = RUNS / "north-star-fast-turn-preview-physics-dev-v1"
    motion = RUNS.parent / "control_gs/motions.py"
    scratch = ridge / "isaac-work"
    for row in clips(corpus):
        key = row["clip_id"]
        if row["split"] in {"train", "validation"} and not (corpus / "motion" / (key + ".npz")).exists():
            subprocess.run([sys.executable, "-B", str(motion), "corpus", "--clip", key, "--design",
                            str(corpus / "design.json"), "--scratch", str(scratch), "--isaac", sys.executable],
                           check=True)
    for row in clips(turns):
        key = row["clip_id"]
        case = turns / "physical" / key
        if (case / "wire.json").is_file() and (case / "physics/trajectory.npz").is_file():
            continue
        case.parent.mkdir(exist_ok=True, parents=True)
        if case.exists():
            raise RuntimeError(f"Incomplete input at {case}. Use a fresh workspace or restore the original files.")
        with tempfile.TemporaryDirectory(dir=case.parent, prefix=".turn-") as tmp:
            out = Path(tmp) / key
            out.mkdir()
            env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            subprocess.run([sys.executable, "-Bu", str(turns / "native.py"), key, str(out)],
                           cwd=turns, env=env, check=True)
            out.replace(case)
    subprocess.run([sys.executable, "-B", str(ridge / "motion.py")], cwd=ridge, check=True)


if __name__ == "__main__":
    prepare()
