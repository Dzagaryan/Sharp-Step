"""An ingress limited to published high-level and actuator commands."""
import sys
from pathlib import Path
import numpy as np
RUNS=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(RUNS/'north-star-window-command-live-v1'),str(RUNS/'north-star-preview-mechanism-v1')]
from input_features import predict,LAGS
from preview_api import OFF
def estimate(stream,center,lock,mode,payload,preview_weights):
    has_joint=mode in ('A','AP')
    assert set(stream)==({'cmd','target'} if has_joint else {'cmd'})
    assert all(np.max(cols[1])<lock-1e-10 for cols in stream.values())
    base,valid=predict(stream,'A' if has_joint else 'B',lock,True)
    assert valid
    if mode in ('A','B') or payload is None or payload['sim_s']>lock:return base
    p=payload['packet'];query=center+OFF
    future=(query>lock+1e-12)&(query>=p['apply_sim_s']-1e-12)&(query<p['end_sim_s']-1e-12)
    latest=float(stream['cmd'][2][-1,2]);dv=future*(p['yaw_rad_s']-latest)
    return base+((dv/preview_weights['scale'])@preview_weights['weights']).reshape(5,6)
