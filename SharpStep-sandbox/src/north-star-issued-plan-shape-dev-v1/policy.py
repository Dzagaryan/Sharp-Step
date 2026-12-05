"""A frozen residual over actual issued motor history. No branch ID or future sensor input."""
import numpy as np
TAPS=np.array([-.240,-.160,-.120,-.080,-.040,-.020,0.,.010])
YAW_ATOL=1e-6

def add_plan(j,center,lock,last_gyro,last_issued_yaw,weights,received,gate):
    if received is None or received['sim_s']>lock+1e-12:
        return j.copy(),False
    p=received['packet']
    active=(center+TAPS>=p['apply_sim_s']-1e-12)&(center+TAPS<p['end_sim_s']-1e-12)
    if not active.any() or (gate and abs(last_issued_yaw-p['yaw_rad_s'])<=YAW_ATOL):
        return j.copy(),False
    signal=active*(float(p['yaw_rad_s'])-float(last_gyro))
    delta=((signal/weights['scale'])@weights['weights']).reshape(5,6)
    return j+delta,True
