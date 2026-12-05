"""Read each registered route once all its original live and calibration assignments are terminal."""
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parent
archive=root.parent/"north-star-acquisition-confirm-v1"
design=json.loads((archive/"design.json").read_text())
routes={name for name,branch in design["assignments"]}
while routes:
    done=[]
    for route in sorted(routes):
        for kind,field in (("cases","order"),("clock","calibration")):
            paths=[archive/kind/("-".join(map(str,row)))/"finished.txt" for row in design[field] if row[0]==route]
            if not paths or not all(p.is_file() for p in paths):
                break
        else:
            subprocess.run([sys.executable,"records.py","--route",route],cwd=root,check=True)
            print("verified",route,flush=True)
            done.append(route)
    routes.difference_update(done)
    if routes and not done:
        time.sleep(2)
