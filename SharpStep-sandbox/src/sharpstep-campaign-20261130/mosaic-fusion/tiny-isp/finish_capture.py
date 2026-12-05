"""Use available CPUs for still unclaimed native recaptures; per-family file locks prevent duplication."""
import subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from layout import *
todo=[k for k in CASES if not (D/'actors'/(k+'.npz')).exists() and not (D/'locks'/k).exists()]
def worker(ix):
    for k in todo[ix::3]:
        subprocess.run(['taskset','-c',f'{24+2*ix},{25+2*ix}',sys.executable,str(D/'record.py'),'one',k],check=True)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:list(pool.map(worker,range(3)))
