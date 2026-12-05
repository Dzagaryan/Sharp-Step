"""Независимые процессы для каждого проезда, по одному наблюдателю на CPU."""
import concurrent.futures,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent
def run(dest,cores):
    rows=json.loads((H/'design.json').read_text())['assignments']
    def scan(core):
        for rid,arm in rows[cores.index(core)::len(cores)]:
            path=H/'cases'/f'{rid}-{arm}'
            while not (path/'finished.txt').exists():
                if (path/'failed.txt').exists():raise RuntimeError(path)
                time.sleep(.5)
            subprocess.run(['taskset','-c',str(core),sys.executable,'-Bu',str(H/'score.py'),rid,arm,dest],check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    with concurrent.futures.ThreadPoolExecutor(len(cores)) as pool:list(pool.map(scan,cores))
if __name__=='__main__':run(sys.argv[1],list(map(int,sys.argv[2].split(','))))
