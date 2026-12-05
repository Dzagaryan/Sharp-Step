"""Повтор каждой оптической сверки после освобождения станционных процессоров."""
import os,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parent
d=__import__('json').loads((R/'design.json').read_text())
while not (R/'station-released-utc.txt').is_file():
    if list((R/'cases').glob('*/failed.txt')):raise SystemExit('Нативная ошибка')
    time.sleep(1)
while not all((R/'scores'/f'{r}-{a}.json').is_file() for r,a in d['assignments']):
    time.sleep(1)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
p='/home/robotics/controlr-rsi-repro/venv/bin/python'
subprocess.run(['taskset','-c','26',p,'summarize.py'],cwd=R,env=env,check=True)
subprocess.run(['python3','audits.py','--repeat','--station-free'],cwd=R,env=env,check=True)
subprocess.run(['taskset','-c','26',p,'summarize.py','--check'],cwd=R,env=env,check=True)
