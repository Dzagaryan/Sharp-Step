"""Launch the pre-assigned native-rate mechanism trials."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent

def launch(job):
    folder,c,arm=job
    out=folder/c/arm
    if (out/"vision/controller.json").exists():
        return
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.with_suffix(".log").open("w") as log:
        subprocess.run(["bash",str(HERE/"run_single_sim.sh"),str(HERE/"native_servo.py"),
                        "--design",str(folder/"design.json"),"--clip",c,"--arm",arm,"--output",str(out)],
                       stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve();d=json.loads((root/"registration.json").read_text())
    jobs=[(root/f"rate-{hz}",r["clip_id"],arm) for r in d["clips"] for arm in d["arms"] for hz in d["physics_clocks"]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(launch,jobs))
