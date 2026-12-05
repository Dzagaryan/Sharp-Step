from pathlib import Path
import os,subprocess,time
root=Path(__file__).resolve().parent
py='/home/robotics/controlr-rsi-repro/venv/bin/python'
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def score(name):subprocess.run(['taskset','-c','30',py,'score.py',name],cwd=root,env=env,check=True)
while len(list((root/'core').glob('*/end.txt')))<19:time.sleep(2)
score('core');score('positive');subprocess.run(['python3','confirm.py'],cwd=root,check=True)
if (root/'confirm').exists():score('confirm')
