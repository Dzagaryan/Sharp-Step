import argparse,datetime,json,os,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
H=Path(__file__).resolve().parent;d=json.loads((H/'design.json').read_text())
P='/home/robotics/controlr-rsi-repro/venv/bin/python'
def work(row,folder,cpu):
    rid,a=row;case=H/'cases'/f'{rid}-{a}';ds=H/folder;ds.mkdir(exist_ok=True)
    while not (case/'finished.txt').exists():
        if (case/'failed.txt').exists():raise RuntimeError(case)
        time.sleep(.5)
    path=ds/f'{rid}-{a}.json'
    if path.exists():return
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with (H/(folder+'-'+case.name+'.log')).open('w') as log:
        subprocess.run(['taskset','-c',str(cpu),P,'-B',str(H/'score.py'),rid,a,str(ds)],cwd=H,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    if folder=='checked':
        primary=H/'scores'/path.name
        while not primary.exists():time.sleep(.25)
        assert path.read_bytes()==primary.read_bytes()
if __name__=='__main__':
    g=argparse.ArgumentParser();g.add_argument('--cores',default='30');g.add_argument('--wait-station',action='store_true');g.add_argument('--folder',choices=['scores','checked'],default='scores');a=g.parse_args()
    if a.wait_station:
        while not (H/'assignments-station-released.txt').is_file():time.sleep(1)
    cpus=[int(i) for i in a.cores.split(',')]
    def lane(j):
        for row in d['assignments'][j::len(cpus)]:work(row,a.folder,cpus[j])
    with ThreadPoolExecutor(len(cpus)) as ex:list(ex.map(lane,range(len(cpus))))
