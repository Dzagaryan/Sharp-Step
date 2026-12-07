"""Restore the pinned upstream implementations inside the prepared run directory."""
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def restore(name, entry):
    repo = HERE / name
    commit = entry["commit"]
    if not repo.exists():
        subprocess.run(["git", "clone", "--no-checkout", entry["url"], str(repo)], check=True)
        subprocess.run(["git", "checkout", "--detach", commit], cwd=repo, check=True)
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if current != commit:
        raise RuntimeError(f"{repo}: expected {commit}, found {current}")
    if "patch" in entry:
        patch = str(HERE / entry["patch"])
        if subprocess.run(["git", "apply", "--reverse", "--check", patch], cwd=repo,
                          stderr=subprocess.DEVNULL).returncode:
            subprocess.run(["git", "apply", "--check", patch], cwd=repo, check=True)
            subprocess.run(["git", "apply", patch], cwd=repo, check=True)


if __name__ == "__main__":
    if HERE.parent.name != "runs":
        raise SystemExit("Run this copy inside the workspace created by prepare_workspace.py.")
    for name, entry in json.loads((HERE / "upstream.json").read_text()).items():
        restore(name, entry)
