"""Use the identical paced station and launcher after all counterfactual physics has released it."""
import importlib.util, json, fcntl, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent; BASE=ROOT.parent/"north-star-window-live-v1"
spec=importlib.util.spec_from_file_location("window_launcher",BASE/"run.py")
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
runner.ROOT=ROOT
D=json.loads((ROOT/"design.json").read_text())
if __name__=="__main__":
    with (BASE/"station.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        subprocess.run(["sha256sum","--quiet","-c","registration.sha256"],cwd=ROOT,check=True)
        runner.lane("live",0,1,D["order"])
