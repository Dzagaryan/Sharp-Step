"""Launch the registered native recorder with separate writable caches."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SEEDS = json.loads((HERE/"design.json").read_text())["clips"]
def run_lane(lane):
    for c in SEEDS[lane::2]:
        key = c["clip_id"]
        if (HERE/"motion"/f"{key}.json").exists():
            continue
        command = ["taskset","-c",("18,19","20,21")[lane],sys.executable,"-B",
                   str(HERE.parents[2]/"control_gs/motions.py"),"corpus","--clip",key,
                   "--design",str(HERE/"design.json"),"--scratch",f"/tmp/sharpstep-confirm-20261128-n{lane}"]
        p = subprocess.run(command,capture_output=True,text=True)
        if p.returncode:
            target = HERE/"failures"
            target.mkdir(exist_ok=True)
            log = Path(f"/tmp/sharpstep-confirm-20261128-n{lane}/seed-{c['seed']}.log")
            (target/f"{key}.log").write_text(p.stdout+p.stderr+(log.read_text() if log.exists() else ""))
        print(key,p.returncode,flush=True)
if __name__ == "__main__":
    subprocess.run(["sha256sum","--quiet","-c","freeze.sha256"],cwd=HERE,check=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run_lane,range(2)))
