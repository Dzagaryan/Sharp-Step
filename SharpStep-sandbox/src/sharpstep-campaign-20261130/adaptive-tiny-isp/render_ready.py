"""Consume finished native pose archives on separate cores; keep all preregistered seeds."""
from shared import *
import os,time,sys,subprocess
from concurrent.futures import ThreadPoolExecutor
def lane(core,ids):
    for i in ids:
        path=D/'test/runs'/f'cfa-test-{i:02}'/'vision/audit.json'
        while not path.exists():time.sleep(.4)
        assert read(path)['status']=='complete'
        subprocess.run(['taskset','-c',str(core),sys.executable,str(D/'render_one.py'),str(i),str(core)],check=True)
if __name__=='__main__':
    cs=[int(x) for x in sys.argv[1:]]
    ids=np.arange(1,25);np.random.default_rng(864912).shuffle(ids)
    with ThreadPoolExecutor(len(cs)) as pool:list(pool.map(lambda j:lane(cs[j],ids[j::len(cs)]),range(len(cs))))
