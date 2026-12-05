from pathlib import Path
import sys
import numpy as np
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent/'causal-peer-audit'))
from landmarks import fit_phys,data,GEOM,save
if __name__=='__main__':
    dev,_=data('dev')
    out={str(h-20):fit_phys(dev,h)[0].tolist() for h in GEOM}
    save(H/'response.json',dict(families=len(dev),from_onset_ms=out))
