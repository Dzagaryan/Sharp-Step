"""Пересчёт не использует выделенную нативную станцию."""
import json,os,subprocess,time
from pathlib import Path
r=Path(__file__).resolve().parent
d=json.loads((r/'design.json').read_text())
def run(cmd):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    subprocess.run(['taskset','-c','26,28,30']+cmd,cwd=r,env=env,check=True)
while not (r/'station-released-utc.txt').is_file() or not all((r/'scores'/(i+'-'+a+'.json')).is_file() for i,a in d['assignments']):
    if list((r/'cases').glob('*/failed.txt')):raise RuntimeError('Нативная ошибка')
    time.sleep(1)
p='/home/robotics/controlr-rsi-repro/venv/bin/python'
run([p,'summarize.py'])
run(['python3','audits.py','--repeat'])
run([p,'summarize.py','--check'])
run(['python3','report.py'])
run(['python3','seal.py'])
for name in ('registration','implementation','sources','physical','completed'):run(['sha256sum','--quiet','-c',name+'.sha256'])
run(['sha256sum','completed.sha256'])
