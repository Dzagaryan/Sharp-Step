"""Run the CPU gallery study alongside the frozen GPU campaigns."""
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE/'exemplar-memory'


def wait(path):
    while not path.is_file():
        time.sleep(8)


def worker(script, args, log):
    with (ROOT/(log+'.log')).open('a') as out:
        subprocess.run([sys.executable,'-Bu',script,*args], cwd=HERE, stdout=out, stderr=subprocess.STDOUT, check=True)


if __name__=='__main__':
    wait(ROOT/'smoke.json');wait(ROOT/'historical/complete.json')
    worker('exemplar_study.py',['train'],'train')
    wait(HERE/'sharp-hypotheses/cache/validation/complete.json')
    worker('exemplar_study.py',['validation-data'],'validation-data')
    worker('exemplar_study.py',['evaluate'],'evaluate')
    worker('exemplar_restore.py',['--verify'],'replay')
    from followup_jobs import publish
    publish()
