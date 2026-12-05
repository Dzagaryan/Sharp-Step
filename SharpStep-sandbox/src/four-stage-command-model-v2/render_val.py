from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;OPT=HERE.parent/'four-stage-rates-optics-v1'
sys.path.insert(0,str(OPT))
import acquisition
# Keep the original library/resolution/noise model; save independently created validation images here.
acquisition.HERE=HERE
def one(i):
    dest=HERE/'acquisitions'/f'{i}.npz'
    if not dest.exists():acquisition.render(i)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(one,range(41,51)))
