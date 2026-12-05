from pathlib import Path
import subprocess,time,os
r=Path(__file__).resolve().parent;s=r.parent/'north-star-mixed-material-phase-confirm-v1/station-released-utc.txt'
while not s.is_file():time.sleep(8)
subprocess.run(['taskset','-c','25','/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-B','compare_after_release.py'],cwd=r,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
