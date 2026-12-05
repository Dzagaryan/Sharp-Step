"""Start competing resource allocations only after the concurrently scored five has finished."""
from pathlib import Path
import os
import subprocess
import sys
import time
here=Path(__file__).resolve().parent
while not (here.parent/'fresh/results.json').is_file():time.sleep(2)
env={**os.environ,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
for script in ('run.py','report.py'):
    subprocess.run([sys.executable,'-u',str(here/script)],check=True,env=env)
