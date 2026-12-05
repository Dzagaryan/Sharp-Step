from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import subprocess
import sys

HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("native_lanes", HERE.parent/"closed-loop-pointing/launch.py")
prior = importlib.util.module_from_spec(s)
s.loader.exec_module(prior)
prior.here = HERE
prior.cores = ("2,3","6,7","10,11","12,13","14,15","18,19","24,25","26,27")
if __name__=="__main__":
    subprocess.run(["sha256sum", "--quiet", "-c", "design.sha256"], cwd=HERE, check=True)
    with ThreadPoolExecutor(len(prior.cores)) as pool:
        list(pool.map(prior.lane, range(len(prior.cores))))
    subprocess.run([sys.executable, "-B", str(HERE/"evaluate.py")], cwd=HERE, check=True)
