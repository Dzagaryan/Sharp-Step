"""Online causally gated nominal GS20 motion forecaster for a Go2 servo loop."""
from bisect import bisect_right
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1] / 'runs/north-star-motion-dev-v1'
OFFSETS = np.array([-.010, -.005, 0., .005, .010])
LAGS = {'imu': (0,.05,.10,.20), 'stance': (0,.02,.04,.08,.12), 'joint': (0,.02,.04,.08,.12),
        'cmd': (0,.04,.10,.20), 'target': (0,.02,.04,.08,.12)}


class PacketHistory:
    def __init__(self, transport_s):
        self.transport_s = transport_s
        self.measured, self.arrivals, self.records = [], [], []

    def add(self, t, values):
        if self.measured and t <= self.measured[-1]:
            raise ValueError('Each stream requires strictly increasing timestamps')
        self.measured.append(t)
        self.arrivals.append(t + self.transport_s)
        self.records.append(np.array(values, dtype=np.float32, copy=True))

    def get(self, cutoff, lags):
        times = cutoff - np.asarray(lags)
        ix = [bisect_right(self.arrivals, t+1e-12)-1 for t in times]
        if ix[-1] < 0:
            raise ValueError('Insufficient delivered history at requested cutoff')
        return np.stack([self.records[j] for j in ix]), times-np.array([self.measured[j] for j in ix])


class ServoMotion:
    """Emit [5,6] translation/rotvec in center-frame FLU at −10,−5,0,5,10 ms.

    Feed native 200 Hz telemetry and 50 Hz issued events, both in simulator seconds.
    Nominal delivery includes IMU 10Hz/+20ms, contact 100Hz/+5ms, q,dq 50Hz/+20ms.
    The caller must only feed acquired events. Retrospective cutoff queries additionally
    gate each stream by simulated delivery. Accuracy is measured at opening and closing;
    between them the separately trained heads are linearly interpolated. Requests outside
    the 20ms window use the nearest head and remain extrapolations in horizon.
    """
    def __init__(self, model_dir=MODEL_DIR, command_transport_s=0.):
        self.channels={k:PacketHistory(delay) for k,delay in {'imu':.020,'joint':.020,'stance':.005,
                        'cmd':command_transport_s,'target':command_transport_s}.items()}
        self.models = {}
        for phase, prefix in (('open','preopen'), ('close','nominal')):
            for mode in ('S_joint','C_joint'):
                with np.load(Path(model_dir)/f'model-{prefix}-{mode}.npz', allow_pickle=False) as weights:
                    self.models[phase,mode] = tuple(weights[key] for key in ('mean','scale','weights','intercept'))
        self.last_valid = False

    def telemetry(self, t, gyro, acc, q, dq, contacts):
        tick=round(t/.005)
        if abs(t-.005*tick)>1e-8:
            raise ValueError('Expected native 200 Hz physics timestamp')
        if tick%20==0:
            self.channels['imu'].add(t,np.concatenate([gyro,acc]))
        if tick%4==0:
            self.channels['joint'].add(t,np.concatenate([q,dq]))
        if tick%2==0:
            self.channels['stance'].add(t,contacts)

    def issued(self, t, fullbodycommand3, processed_joint_targets12):
        self.channels['cmd'].add(t,fullbodycommand3)
        self.channels['target'].add(t,processed_joint_targets12)

    def _head(self, phase, mode, features):
        mean,scale,weights,bias=self.models[phase,mode]
        scaled=(features-mean)/scale
        return (np.einsum('i,ij->j',scaled,weights,optimize=False)+bias).reshape(5,6)

    def predict(self, center_s, cutoff_s, mode='C_joint'):
        if mode not in ('S_joint','C_joint','gyro'):
            raise ValueError(f'Unknown motion mode {mode}')
        # Causal startup rule matches the complete-record offline scorer on every method.
        required=('imu','stance','joint') if mode!='C_joint' else tuple(LAGS)
        self.last_valid=all(self.channels[k].arrivals and self.channels[k].arrivals[0]+LAGS[k][-1]<=cutoff_s+1e-12 for k in required)
        if not self.last_valid:
            return np.zeros((5,6),np.float32)
        imu,imu_age=self.channels['imu'].get(cutoff_s,LAGS['imu'])
        prior=np.zeros((5,6));prior[:,3:]=OFFSETS[:,None]*imu[0,:3]
        if mode=='gyro':
            return prior.astype(np.float32)
        stance,stance_age=self.channels['stance'].get(cutoff_s,LAGS['stance'])
        stance=stance.clip(0,200)
        joints,joint_age=self.channels['joint'].get(cutoff_s,LAGS['joint'])
        q=joints[:,:12]
        parts=[imu.ravel(),imu_age,stance.ravel(),stance_age,np.diff(stance,axis=0).ravel(),
               joints.ravel(),joint_age,np.diff(q,axis=0).ravel()]
        if mode=='C_joint':
            cmd,cmd_age=self.channels['cmd'].get(cutoff_s,LAGS['cmd'])
            target,target_age=self.channels['target'].get(cutoff_s,LAGS['target'])
            parts += [cmd.ravel(),cmd_age,target.ravel(),target_age,np.diff(target,axis=0).ravel(),
                      np.diff(cmd,axis=0).ravel(),(target-q).ravel()]
        fv=np.concatenate(parts)
        mix=float(np.clip((cutoff_s-center_s+.010)/.020,0.,1.))
        if mix<=1e-10:
            estimates=self._head('open',mode,fv)
        elif mix>=1.-1e-10:
            estimates=self._head('close',mode,fv)
        else:
            estimates=(1-mix)*self._head('open',mode,fv)+mix*self._head('close',mode,fv)
        return (prior+estimates).astype(np.float32)
