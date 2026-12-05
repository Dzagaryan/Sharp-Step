from pathlib import Path
import time,subprocess,hashlib,json,os
R=Path(__file__).resolve().parent;SRC=R.parent/'north-star-native-full-proprioception-dev-v1';OPT=R.parent/'north-star-mixed-material-phase-confirm-optics-v1'
py='/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python'
while not (OPT/'repeat-ok.txt').exists() or not all((R/(r+'.json')).exists() for r in ('anticipate-01','anticipate-04')):time.sleep(2)
time.sleep(.5)
outdir=SRC/'cases';d=json.loads((SRC/'design.json').read_text());files=[SRC/'registration.sha256',SRC/'design.json',SRC/'implementation.sha256']
for r in ('anticipate-01','anticipate-04'):
    for arm in ('RSfull','RQ','RSfullQ','RS'):
        p=outdir/f'{r}-{arm}'
        for n in ('finished.txt','physics/trajectory.npz','actors.npz','events.json','physical-target.npz','vision/frames.npz','vision/motor-rgb.npz','target-witness.json'):files.append(p/n)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
(R/'inputs.sha256').write_text(''.join(digest(p)+'  ../'+str(p.relative_to(R.parent))+'\n' for p in sorted(files)))
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
subprocess.run(['taskset','-c','27',py,'-B','report.py'],cwd=R,env=env,check=True)
names=['REGISTRATION.md','registered-utc.txt','registration.sha256','scorer.sha256','score.py','collect.py','report.py','finalize.py','inputs.sha256','results.json','README.md','reproduce.sh','anticipate-01.json','anticipate-04.json']
with (R/'completed.sha256').open('w') as out:subprocess.run(['sha256sum',*names],cwd=R,stdout=out,check=True)
subprocess.run(['taskset','-c','27,29','bash','reproduce.sh'],cwd=R,env=env,check=True)
print('Successfully reproduced eight optical outputs',flush=True)
