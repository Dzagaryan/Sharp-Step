"""Изолированные нативные исполнители, без повторов ради исхода."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parent;WIDE=ROOT.parent/'north-star-moving-target-wide-dev-v1'
s=importlib.util.spec_from_file_location('wide_executor',WIDE/'collect.py');exe=importlib.util.module_from_spec(s);s.loader.exec_module(exe);exe.ROOT=ROOT
ap=argparse.ArgumentParser();ap.add_argument('--repeat',action='store_true');ap.add_argument('--cpus',nargs='+',type=int,default=[26,28,30]);args=ap.parse_args()
d=json.loads((ROOT/'design.json').read_text());jobs=d['verification_repeats' if args.repeat else 'assignments']
for file in ('registration.sha256','frozen.sha256'):subprocess.run(['sha256sum','--quiet','-c',file],cwd=ROOT,check=True)
with ThreadPoolExecutor(len(args.cpus)) as pool:
    for f in [pool.submit(exe.lane,jobs[i::len(args.cpus)],cpu,'repeat' if args.repeat else 'cases') for i,cpu in enumerate(args.cpus)]:f.result()
