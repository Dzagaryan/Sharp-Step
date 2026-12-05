"""Generate frozen expected bytes independently of the optimized implementation on all old VAL."""
from pathlib import Path
import zlib, os, sys, json
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from additional import predict
from scorer import BurstScorer
from samples import SRC,LEVELS
from cfa import mosaic
import numpy as np,torch,cv2

def lane(i):
    os.sched_setaffinity(0,{(2,4,6,7)[i]});cv2.setNumThreads(1);torch.set_num_threads(1)
    model=BurstScorer(1)
    from scorer import Residual,frozen_base
    head=Residual().eval().to(memory_format=torch.channels_last)
    head.load_state_dict(torch.load(HERE.parent/'models/base_refit.pt',weights_only=True,map_location='cpu'));core=frozen_base()
    for k in range(31+i,46,4):
        key=f'{k:04}'
        for st in (38,98):
            with np.load(SRC/'images'/key/f'{st}.npz') as ar:
                for l,ms in LEVELS:
                    dest=HERE/'references'/key/f'{st}-{l}.npz';dest.parent.mkdir(exist_ok=True,parents=True)
                    if dest.is_file():continue
                    raw=np.stack([mosaic(v) for v in ar[f'raw_{l}_{ms}'][-12:]])
                    expect=model.predict_sequence(raw,l,ms,('base','rgb'))
                    expect.update(predict(raw,l,ms,core,head));np.savez(dest,**expect)
            print(key,st,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:list(p.map(lane,range(4)))
