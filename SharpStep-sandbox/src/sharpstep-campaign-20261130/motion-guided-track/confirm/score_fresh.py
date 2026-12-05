from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import run as e
import extra
from tracking import ARMS,track
def load(stage,spec):
    key=spec['clip_id'];path=D/'rendered'/(key+'.json')
    while not path.exists():time.sleep(1)
    windows=e.read(path)['windows'];groups=[]
    if not windows:return ([],[],[]),[],None
    with np.load(D/'motion'/(key+'.npz')) as z:gyro=e.sensors(z)
    with np.load(D/'observations'/(key+'.npz')) as z:
        for s in windows:
            stem=str(s)+'_';groups.append((s,z[stem+'centers'],z[stem+'photon'],z[stem+'truth'],int(z[stem+'n_all'])))
    return gyro,groups,None
def alltrack(arm,*args,**kw):
    return (extra.track if arm in extra.EXTRA else track)(arm,*args,**kw)
def lane(payload):
    core,rows=payload;os.sched_setaffinity(0,{core})
    e.H=D;e.get_data=load;e.ARMS=ARMS+extra.EXTRA;e.track=alltrack
    for spec in rows:e.evaluate('confirmation',spec)
if __name__=='__main__':
    s=e.read(D/'design.json')['clips'];cpus=(2,4,6,7)
    with ProcessPoolExecutor(4) as pool:list(pool.map(lane,[(c,s[i::4]) for i,c in enumerate(cpus)]))
