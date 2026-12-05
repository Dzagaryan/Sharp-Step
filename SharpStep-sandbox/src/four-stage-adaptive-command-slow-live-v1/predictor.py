"""Frozen point estimators; the A branch accepts only issued command histories."""
from pathlib import Path
import sys
import numpy as np
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'four-stage-command-model-v2'),str(H.parent/'four-stage-sensor-streams-v1')]
from models import CommandModel
from gyro import calibrated_threshold,physical_gyro_batch,predict_physical_gyro_received
from streams import DIMS
NAMES=('body','target')
ARMS=('A-MLP','B-gyro','V-gyro','B-shared')
class Predictor:
    def __init__(self,arm):
        assert arm in ARMS;self.arm=arm
        self.mlp=CommandModel('mlp30') if arm in ('A-MLP','B-shared') else None
        self.limit=calibrated_threshold()
    def __call__(self,ready,epoch,src):
        if self.arm in ('B-gyro','V-gyro'):
            return predict_physical_gyro_received(self.arm[0],ready,epoch,src)
        x={k:src[k] for k in NAMES}
        cut=np.array([ready]);center=np.array([epoch])
        base=self.mlp.batch(x,cut,center)
        if self.arm=='A-MLP':return base[0]
        return physical_gyro_batch('B',cut,center,{'imu':src['imu']},baseline=base)[0]
