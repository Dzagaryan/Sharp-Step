"""Supplementary causal angular-rate fusion, calibrated only on TRAIN routes."""
import argparse
import json
from functools import lru_cache

import numpy as np

from streams import (HERE, TOL, Profile, StreamPredictor, predict_received_batch,
                     values_at, wait_until)

THRESHOLDS_MS = np.array([-1, 0, 2.5, 5, 10, 15, 20, 30, 40, 60, 100, 250])


def gyro_support(streams, cutoffs, epochs):
    """Interpolated body gyro and mean distance to its causal supporting samples."""
    if 'imu' not in streams or not len(streams['imu'][0]):
        return np.zeros((len(epochs),3)), np.full(len(epochs), np.inf)
    measured, _, values = streams['imu']
    _, _, last, _ = values_at(streams, 'imu', cutoffs, epochs)
    bound = np.maximum(last, 0)
    left = np.minimum(np.searchsorted(measured, epochs + TOL, side='right') - 1, bound).clip(0)
    right = np.minimum(left + 1, bound)
    start, end = measured[left], measured[right]
    blend = np.divide(epochs-start, end-start, out=np.zeros(len(epochs)), where=end>start).clip(0,1)
    gyro = values[left,:3] * (1-blend[:,None]) + values[right,:3] * blend[:,None]
    distance = (1-blend)*np.abs(epochs-start) + blend*np.abs(end-epochs)
    distance[last < 0] = np.inf
    return gyro, 1000 * distance


@lru_cache(maxsize=1)
def calibrated_threshold():
    return json.loads((HERE/'gyro-calibration.json').read_text())['threshold_ms']


def physical_gyro_batch(mode, cutoffs, epochs, streams, *, baseline=None):
    y = predict_received_batch(mode, cutoffs, epochs, streams) if baseline is None else baseline.copy()
    if mode != 'A':
        gyro, distance = gyro_support(streams, cutoffs, epochs)
        take = distance <= calibrated_threshold() + TOL
        y[take,3:] = gyro[take]
    return y


def predict_physical_gyro_received(mode, ready_s, epoch_s, streams):
    return physical_gyro_batch(mode, np.array([ready_s]), np.array([epoch_s]), streams)[0]


class PhysicalGyroPredictor(StreamPredictor):
    """Identical predict/batch API and scheduling to StreamPredictor."""
    def batch(self, mode, cutoffs, epochs, profile=Profile()):
        cutoffs, epochs = np.broadcast_arrays(np.asarray(cutoffs,float), np.asarray(epochs,float))
        baseline, ready, timeout = super().batch(mode, cutoffs, epochs, profile)
        if mode == 'A':
            return baseline, ready, timeout
        return physical_gyro_batch(mode, ready, epochs, self.source(profile), baseline=baseline), ready, timeout


def calibrate():
    from train import reference
    configs=(Profile(), Profile(10,50,200,20,1), Profile(50,200,10,5,0),
             Profile(200,20,50,20,1), Profile(10,20,10,20,0), Profile(50,50,50,5,1))
    centers=(np.arange(150)+.5)/30
    total=np.zeros(len(THRESHOLDS_MS))
    n=0
    for rid in range(1,41):
        pred=StreamPredictor(rid)
        truth=reference(rid,centers)[:,3:]
        for conf in configs:
            src=pred.source(conf)
            post=centers+.012
            for ready in [centers-.020,post,wait_until(src,post)[0]]:
                y=predict_received_batch('B',ready,centers,src)
                gyro, distance=gyro_support(src,ready,centers)
                err=lambda a: np.sum((a-truth)**2,axis=1)
                losses=np.where(distance[:,None]<=THRESHOLDS_MS[None,:]+TOL,err(gyro)[:,None],err(y[:,3:])[:,None])
                total+=losses.sum(0)
                n+=len(centers)
    return dict(routes='01..40',scenarios_per_route=18,count=n,threshold_ms=float(THRESHOLDS_MS[np.argmin(total)]),
                thresholds_ms=THRESHOLDS_MS.tolist(),angular_rmse=np.sqrt(total/n).tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output')
    args=parser.parse_args()
    (HERE/args.output).write_text(json.dumps(calibrate(),indent=2)+'\n')
