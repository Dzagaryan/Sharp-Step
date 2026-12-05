from pathlib import Path
import os,subprocess,concurrent.futures,time,json
R=Path(__file__).resolve().parent;SRC=R.parent/'north-star-native-full-proprioception-dev-v1';OPT=R.parent/'north-star-mixed-material-phase-confirm-optics-v1'
def compute(item):
    cpu,r=item;subprocess.run(['taskset','-c',str(cpu),'/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-B','score.py',r],cwd=R,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),check=True)
if __name__=='__main__':
    while not (OPT/'repeat-ok.txt').exists():time.sleep(8)
    routes=('anticipate-01','anticipate-04');arms=('RSfull','RQ','RSfullQ','RS')
    while not all((SRC/'cases'/f'{r}-{a}'/'finished.txt').exists() for r in routes for a in arms):time.sleep(4)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(compute,zip((27,29),routes)))
