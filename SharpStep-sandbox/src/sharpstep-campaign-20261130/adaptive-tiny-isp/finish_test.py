from shared import *
import subprocess,sys
from concurrent.futures import ThreadPoolExecutor
if __name__=='__main__':
    cs=[int(x) for x in sys.argv[1:]]
    todo=[i for i in range(24,0,-1) if not (D/'test/normal-cache'/ident(i)).exists() and (D/'test/runs'/f'cfa-test-{i:02}'/'vision/audit.json').exists()]
    def lane(j):
        for i in todo[j::len(cs)]:
            subprocess.run(['taskset','-c',str(cs[j]),sys.executable,str(D/'render_one.py'),str(i),str(cs[j])],check=True)
    with ThreadPoolExecutor(len(cs)) as pool:list(pool.map(lane,range(len(cs))))
