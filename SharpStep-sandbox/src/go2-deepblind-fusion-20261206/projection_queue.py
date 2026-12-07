"""Run clipped-candidate controls and privileged training targets, then export comparisons."""
import subprocess
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE/'exemplar-projection'
if __name__=='__main__':
    for action,gate in [('train',ROOT/'smoke.json'),('evaluate',HERE/'exemplar-memory/validation/complete.json')]:
        while not gate.is_file():time.sleep(8)
        with (ROOT/(action+'.log')).open('a') as log:
            subprocess.run([sys.executable,'-Bu','exemplar_projection.py',action],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
    from followup_jobs import publish
    publish()
