import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
prior = ROOT.parent / "north-star-window-live-v1"
spec = importlib.util.spec_from_file_location("shared_station", prior / "run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
runner.ROOT = ROOT

if __name__ == "__main__":
    with (prior / "station.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in ("registration.sha256", "integration.sha256"):
            subprocess.run(["sha256sum", "--quiet", "-c", name], cwd=ROOT, check=True)
        chosen = json.loads((ROOT / "selected.json").read_text())
        assert chosen["shot"] or chosen["radiance"]
        runner.lane("live", 0, 1, json.loads((ROOT / "design.json").read_text())["order"])
