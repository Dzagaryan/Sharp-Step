from pathlib import Path
import subprocess,os,time,datetime
R=Path(__file__).resolve().parent
py='/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python'
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
while not (R.parent/'north-star-mixed-material-phase-confirm-v1/station-released-utc.txt').exists() or len(list((R/'pairs').glob('*.json')))!=40:time.sleep(2)
time.sleep(1)
for f in ('report.py','inputs.py'):subprocess.run(['taskset','-c','27',py,'-B',f],env=env,cwd=R,check=True)
names=['REGISTRATION.md','registered-utc.txt','registration.sha256','scorer.sha256','score.py','collect.py','report.py','inputs.py','inputs.sha256','results.json','README.md','reproduce.sh','finalize.py']+[str(p.relative_to(R)) for p in sorted((R/'pairs').glob('*.json'))]
with (R/'completed.sha256').open('w') as w:subprocess.run(['sha256sum',*names],cwd=R,check=True,stdout=w)
subprocess.run(['taskset','-c','27,29','bash','reproduce.sh'],env=env,cwd=R,check=True)
(R/'repeat-ok.txt').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
