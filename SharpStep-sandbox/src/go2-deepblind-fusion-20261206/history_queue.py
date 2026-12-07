"""Run both raw-history controls, verify working packets and refresh the cumulative PDF."""
import subprocess
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE/'exemplar-history'
if __name__=='__main__':
    for action,gate in [('train',ROOT/'smoke.json'),('evaluate',HERE/'exemplar-memory/validation/complete.json')]:
        while not gate.is_file():time.sleep(8)
        with (ROOT/(action+'.log')).open('a') as log:
            subprocess.run([sys.executable,'-Bu','exemplar_history.py',action],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
    from followup_jobs import publish
    publish()
