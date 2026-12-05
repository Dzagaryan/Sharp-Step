"""Run every frozen episode once its native recorder publishes the metadata."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
CLIPS=[r['clip_id'] for r in json.loads((HERE/'design.json').read_text())['clips']]


def execute(k):
    path=HERE/'clips'/f'{k}.json'
    if path.exists():
        previous=json.loads(path.read_text())
        assert previous['clip_id']==k and len(previous['windows_by_light'])==12
        return k
    until=time.monotonic()+3600
    while not (HERE/'motion'/f'{k}.json').exists():
        if time.monotonic()>until:raise TimeoutError(k)
        time.sleep(2)
    log=HERE/'compute'/f'{k}.log'
    log.parent.mkdir(exist_ok=True)
    with log.open('w') as f:
        subprocess.run([sys.executable,'-B',str(HERE/'experiment.py'),'--clip',k,'--threads','2'],stdout=f,stderr=subprocess.STDOUT,check=True)
    return k


if __name__=='__main__':
    workers=int(os.environ.get('SHARPSTEP_CONFIRM_WORKERS','5'))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending=[pool.submit(execute,k) for k in CLIPS]
        for finished in as_completed(pending):
            print(finished.result(),'finished',flush=True)
