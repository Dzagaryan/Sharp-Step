"""Publish the resource diagnostic, extracted module check and combined report."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
here=Path(__file__).resolve().parent
while not (here/'results.json').is_file():time.sleep(2)
env={**os.environ,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
def run(name,cpu):
    subprocess.run(['taskset','-c',cpu,sys.executable,'-u',str(name)],check=True,env=env)
run(here/'crossing.py','22')
report=json.loads((here/'results.json').read_text())
saved=json.loads((here.parent/'fresh/results.json').read_text())
if all(saved['gates'][k] for k in ('full','lower','pooled')) and any(report['groups'][f'fresh/{q}/optimized']['raw_warm'][1]<=100/3 for q in ('1E','1P','2E','2P')):
    run(here.parent/'build_portable.py','31')
    run(here.parent/'check_portable.py','10')
run(here/'publish.py','31')
run(here.parent/'publish_report.py','31')
