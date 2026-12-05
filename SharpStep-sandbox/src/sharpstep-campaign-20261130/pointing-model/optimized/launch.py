from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import subprocess
import sys
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("coordinate_lanes",HERE.parent/"launch.py")
parent=importlib.util.module_from_spec(s)
s.loader.exec_module(parent)
parent.prior.here=HERE
parent.prior.cores=("2,3","6,7","10,11","14,15","18,19","22,23","26,27","30,31")
if __name__=="__main__":
    subprocess.run(["sha256sum","--quiet","-c","design.sha256"],cwd=HERE,check=True)
    with ThreadPoolExecutor(len(parent.prior.cores)) as pool:
        list(pool.map(parent.prior.lane,range(len(parent.prior.cores))))
    subprocess.run([sys.executable,"-B",str(HERE/"evaluate.py")],cwd=HERE,check=True)
