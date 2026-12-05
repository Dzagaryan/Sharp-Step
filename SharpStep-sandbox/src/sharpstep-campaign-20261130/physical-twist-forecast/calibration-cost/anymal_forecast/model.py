"""GrandTour ANYmal camera-relative predictions from received physical samples."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

HORIZONS=np.array([.020,.055,.100,.160])
HISTORY=np.array([-.100,-.050,-.020,0])

@dataclass
class Observation:
    measured_s: np.ndarray
    received_s: np.ndarray
    values: np.ndarray

    def latest(self,queries,max_age_s,width):
        measured=np.asarray(self.measured_s)
        arrived=np.asarray(self.received_s)
        values=np.asarray(self.values)
        if measured.ndim!=1 or arrived.shape!=measured.shape or values.shape!=(len(measured),width):
            raise ValueError('Observation time and value shapes do not match the declared stream')
        selected=[]
        for t in queries:
            # Ties in measured time use the latest received permissible copy.
            ids=np.flatnonzero((arrived<=t)&(measured<=t)&(measured>=t-max_age_s))
            if not len(ids):
                return None
            order=np.lexsort((arrived[ids],measured[ids]))
            val=values[ids[order[-1]]]
            if not np.isfinite(val).all():
                return None
            selected.append(val)
        return np.stack(selected).astype('f4')

def project_body_velocity(v_body,w_body,camera_lever_in_body,body_from_camera):
    linear=np.asarray(v_body)+np.cross(w_body,camera_lever_in_body)
    transform=np.asarray(body_from_camera)
    return np.concatenate([linear@transform,np.asarray(w_body)@transform],axis=-1)

class Forecast:
    def __init__(self,calibration='full'):
        if calibration not in ('full','short'):
            raise ValueError('Choose full or short GrandTour calibration')
        with np.load(Path(__file__).with_name('weights.npz'),allow_pickle=False) as archive:
            self.models={mode:{k:archive[f'{calibration}_{mode}_{k}'] for k in ('mu','std','ym','coef')} for mode in ('sensor','current')}

    @staticmethod
    def constant(speed):
        velocity=speed[-1,:3].astype('f8');angles=HORIZONS[:,None]*speed[-1,3:]
        delta=Rotation.from_rotvec(.5*angles).apply(HORIZONS[:,None]*velocity)
        return np.concatenate([delta,angles],axis=1)

    def history(self,prop,speed,old_command,current_commands=None):
        prop=np.asarray(prop,dtype='f4');speed=np.asarray(speed,dtype='f4')
        if prop.shape!=(4,56) or speed.shape!=(4,6) or not np.isfinite(speed).all() or not np.isfinite(prop).all():
            raise ValueError('Expected four finite 56D proprioceptive and 6D camera-speed samples')
        base=self.constant(speed)
        if old_command is None:
            return base,'constant'
        old=np.asarray(old_command,dtype='f4')
        if old.shape!=(3,) or not np.isfinite(old).all():
            raise ValueError('Old command must have 3 finite body components')
        x=[speed.astype('f8').ravel(),old,prop.astype('f8').ravel()];mode='sensor'
        if current_commands is not None:
            cmd=np.asarray(current_commands,dtype='f4')
            if cmd.shape!=(4,3) or not np.isfinite(cmd).all():
                raise ValueError('Expected four finite 3D commands')
            diff=cmd-old
            x.extend([cmd.ravel(),diff.ravel(),abs(diff).ravel()]);mode='current'
        w=self.models[mode];features=np.concatenate(x)
        delta=np.clip((features-w['mu'])/w['std'],-12,12)@w['coef']+w['ym']
        return base+delta.reshape(4,6),mode

    def predict(self,target_s,body_imu,state,camera_speed,camera_stim,body_command):
        if not np.isfinite(target_s):
            raise ValueError('Target origin must be finite')
        cutoff=target_s-.005
        qs=cutoff+HISTORY
        speed=camera_speed.latest(qs,.025,6)
        if speed is None:
            raise ValueError('Camera velocity history is incomplete at decision time')
        imu=body_imu.latest(qs,.012,6);prop=state.latest(qs,.025,44);stim=camera_stim.latest(qs,.012,6)
        if imu is None or prop is None or stim is None or body_command is None:
            return self.constant(speed),'constant'
        old=body_command.latest([cutoff-.250],.2,3)
        latest=body_command.latest(qs,.2,3)
        return self.history(np.concatenate([imu,prop,stim],axis=1),speed,None if old is None else old[0],latest)
