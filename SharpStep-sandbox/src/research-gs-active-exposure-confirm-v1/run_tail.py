"""Use spare compute for the last twelve pending registered IDs; the main queue reuses them."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent


def late(k):
    target=ROOT/'clips'/f'{k}.json'
    if target.is_file():return
    # The primary producer begins each ID by opening this log.
    if (ROOT/'compute'/f'{k}.log').exists():return
    with (ROOT/'compute'/f'tail-{k}.log').open('w') as log:
        subprocess.run([sys.executable,'-B',str(ROOT/'experiment.py'),'--clip',k,'--threads','2'],stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    # Preceding benchmarking uses the same workstation and must finish first.
    for _ in range(60):
        f=ROOT.parent/'go2-gs-stream-benchmark-v1/timing-control-arms.json'
        if f.exists() and len(json.loads(f.read_text())['arms'])==6:break
        time.sleep(1)
    with ThreadPoolExecutor(4) as workers:
        for result in workers.map(late,[f'{n:02d}' for n in range(45,33,-1)]):pass
