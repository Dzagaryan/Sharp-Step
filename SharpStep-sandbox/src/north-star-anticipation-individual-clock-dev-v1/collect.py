import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util,json
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parent
src=ROOT.parent/'north-star-moving-target-wide-dev-v1/collect.py'
sp=importlib.util.spec_from_file_location('native_lanes',src);exe=importlib.util.module_from_spec(sp);sp.loader.exec_module(exe);exe.ROOT=ROOT
ap=argparse.ArgumentParser();ap.add_argument('--cpus',nargs='+',type=int,default=[26,28,30]);a=ap.parse_args()
subprocess.run(['sha256sum','--quiet','-c','registration.sha256'],cwd=ROOT,check=True)
d=json.loads((ROOT/'design.json').read_text())['assignments']
with ThreadPoolExecutor(len(a.cpus)) as pool:
    for f in [pool.submit(exe.lane,d[i::len(a.cpus)],c,'cases') for i,c in enumerate(a.cpus)]:f.result()
