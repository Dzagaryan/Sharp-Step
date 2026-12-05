from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,json,os
D=Path(__file__).resolve().parent;project=next(p for p in D.parents if p.name=='runs').parent
def run(lane,items):
    for group,key in items:
        dest=D/group/key;dest.mkdir(exist_ok=True,parents=True)
        if (dest/'finished.txt').exists():continue
        with (dest/'runtime.log').open('a') as log:
            p=subprocess.run(['taskset','-c',f'{24+2*lane},{25+2*lane}','bash',str(project/'control_gs/run_single_sim.sh'),str(D/'native.py'),key,str(dest)],stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:raise RuntimeError(str(dest)+' '+str(p.returncode))
        assert (dest/'physics/trajectory.npz').is_file() and len(json.loads((dest/'frames.json').read_text())['frames'])==150
        (dest/'finished.txt').write_text('0\n');print(group,key,flush=True)
if __name__=='__main__':
    assert json.loads((D.parent/'gate.json').read_text())['pass']
    subprocess.run(['sha256sum','-c','--quiet','freeze.sha256'],cwd=D,check=True)
    spec=json.loads((D/'design.json').read_text());jobs=[('physical',k) for k in spec['order']]+[('repeat',spec['repeat'])]
    with ThreadPoolExecutor(3) as pool:list(pool.map(lambda i:run(i,jobs[i::3]),range(3)))
