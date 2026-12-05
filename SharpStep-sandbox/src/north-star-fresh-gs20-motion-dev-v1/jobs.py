import concurrent.futures,json,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent
d=json.loads((root/'design.json').read_text());which=sys.argv[1]
def lane(i):
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    for c in d['clips'][i::3]:
        key=c['clip_id'];out=root/'images'/key
        while not (root/'physical'/key/'end.txt').exists():time.sleep(1)
        if (root/'physical'/key/'failure.txt').exists():continue
        if which=='optics':args=['optics.py',key,'--out',str(out)]
        elif which=='score':
            while not (out/'complete.json').exists():time.sleep(1)
            args=['score.py',key]
        else:raise ValueError(which)
        subprocess.run(['taskset','-c',str((26,28,30)[i]),'/home/robotics/controlr-rsi-repro/venv/bin/python','-B',*args],cwd=root,env=env,check=True)
with concurrent.futures.ThreadPoolExecutor(3) as ex:list(ex.map(lane,range(3)))
