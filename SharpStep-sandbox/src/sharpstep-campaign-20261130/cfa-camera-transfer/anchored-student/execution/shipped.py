from pathlib import Path
import os
import subprocess
import sys
import time
here=Path(__file__).resolve().parent
while not (here.parent/'portable-check.json').is_file():time.sleep(2)
env={**os.environ,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
subprocess.run(['taskset','-c','10',sys.executable,'-u',str(here.parent/'portable_delivery.py')],check=True,env=env)
