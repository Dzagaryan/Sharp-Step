import sys,json,subprocess,importlib.util,fcntl
from concurrent.futures import ThreadPoolExecutor
from layout import *
from pathlib import Path
src=D.parent/'endpoint/record_actor.py'
s=importlib.util.spec_from_file_location('recapture_native_235',src);native=importlib.util.module_from_spec(s);s.loader.exec_module(native)
native.D=D
def lane(job):
    ix,cpus,total=job
    for k in CASES[ix::total]:
        subprocess.run(['taskset','-c',cpus,sys.executable,str(D/'record.py'),'one',k],check=True)
if __name__=='__main__':
    assert any(g['gate'] for g in json.loads((D/'selection.json').read_text()).values())
    if sys.argv[1]=='one':
        key=sys.argv[2];dest=D/'locks';dest.mkdir(exist_ok=True)
        with (dest/key).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);native.one(key)
    elif sys.argv[1]=='back':
        for key in reversed(CASES):subprocess.run(['taskset','-c',sys.argv[2],sys.executable,str(D/'record.py'),'one',key],check=True)
    else:
        cpus=sys.argv[1:]
        with ThreadPoolExecutor(len(cpus)) as pool:list(pool.map(lane,[(i,c,len(cpus)) for i,c in enumerate(cpus)]))
