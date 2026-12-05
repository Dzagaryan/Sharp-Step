"""Benchmark full-frame options twice on the acquisition station after the native experiment."""
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import time

base = Path(__file__).resolve().parent
release = base.parent/'north-star-preparation-motor-tick-dev-v1/assignments-station-released.txt'
lock_path = base.parent/'north-star-window-live-v1/station.lock'
while not release.is_file():
    time.sleep(2)
with lock_path.open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    (base/'station-start.txt').write_text(datetime.now(timezone.utc).isoformat()+'\n')
    env=dict(os.environ, OMP_NUM_THREADS='4', OMP_PROC_BIND='close', OMP_WAIT_POLICY='passive',
             OMP_PLACES='{10},{0},{2},{4}', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    for out in ('performance.json','performance-repeat.json'):
        subprocess.run(['taskset','-c','0,2,4,10','/home/robotics/controlr-rsi-repro/venv/bin/python',
                        '-B','bench.py',out],cwd=base,env=env,check=True)
    (base/'station-end.txt').write_text(datetime.now(timezone.utc).isoformat()+'\n')
