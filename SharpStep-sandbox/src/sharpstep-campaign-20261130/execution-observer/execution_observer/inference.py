"""Causal probability of a binary motor arbitration outcome on the tested Go2 schedule."""
from pathlib import Path
import math
import numpy as np


OFFSETS_MS = (-20, 0, 5, 10, 20, 40, 60)
CHANNELS = (("imu", 6), ("joints", 24), ("feet", 4), ("motor_echo", 12))


def recent_changes(stream, width, query):
    measured = np.asarray(stream["measured_s"], dtype="f8")
    received = np.asarray(stream["received_s"], dtype="f8")
    values = np.asarray(stream["values"])
    if measured.ndim != 1 or measured.shape != received.shape or values.shape != (len(measured), width):
        raise ValueError("Incompatible sensor stamps and value dimensions")
    if not np.isfinite(measured).all() or not np.isfinite(received).all():
        raise ValueError("Nonfinite sensor timestamp")
    # Convert seconds on one shared local clock to integer nanoseconds before comparisons.
    stamps = np.rint(measured*1e9).astype('i8')
    ready = np.rint(received*1e9).astype('i8')
    if np.any(ready < stamps):
        raise ValueError("Sensor receipt predates measurement")
    picks = []
    for t in query:
        eligible = np.flatnonzero(ready <= t)
        if not len(eligible):
            raise ValueError("No received sample covers one of the required sensor cuts")
        newest = stamps[eligible].max()
        i = eligible[stamps[eligible] == newest][-1]
        picks.append(values[i])
    x = np.asarray(picks, dtype='f8')
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite causal measurement")
    if width == 4:
        x = x.clip(0,200)
    return x[1:] - x[0]


class ExecutionObserver:
    def __init__(self):
        with np.load(Path(__file__).with_name('weights.npz'), allow_pickle=False) as archive:
            self.weights = dict(archive)

    def probability(self, streams, baseline_twist, packet, decision_s, *, include_motor_echo=False):
        times = np.asarray([packet[k] for k in ("issued_s", "received_s", "apply_s", "end_s")] + [decision_s], dtype='f8')
        if not np.isfinite(times).all():
            raise ValueError("Nonfinite timestamp")
        issued, received, apply, end, now = np.rint(times * 1e9).astype('i8')
        if issued > received or received > apply-20_000_000 or end < apply+80_000_000:
            raise ValueError("Expected a previously delivered plan covering the forecast interval")
        offset_ns = now - apply
        if offset_ns not in [v*1_000_000 for v in OFFSETS_MS]:
            raise ValueError("Decision time is outside the seven calibrated offsets")
        previous = np.asarray(baseline_twist, dtype='f8')
        target = np.asarray(packet["twist"], dtype='f8')
        if previous.shape != (3,) or target.shape != (3,) or not np.isfinite(np.r_[previous,target]).all():
            raise ValueError("Expected two finite body twists in m/s, m/s and rad/s")
        if offset_ns <= 0:
            return .5
        origin = apply-5_000_000
        query = [origin, max(origin,now-20_000_000), max(origin,now-10_000_000), now]
        channels = CHANNELS if include_motor_echo else CHANNELS[:3]
        obs = np.concatenate([recent_changes(streams[k],width,query) for k,width in channels], axis=-1).ravel()
        change = target - previous
        features = np.r_[obs, (obs[:,None]*change[None,:]).ravel()]
        suffix = 'targets' if include_motor_echo else 'sensors'
        key = str(offset_ns//1_000_000) + '_' + suffix
        norm = (features-self.weights[key+'_mean']) / self.weights[key+'_scale']
        z = self.weights[key+'_coef'] @ norm + self.weights[key+'_bias'].item()
        return 1/(1+math.exp(-z)) if z >= 0 else math.exp(z)/(1+math.exp(z))


def revise_forecast(sensor_end, applied_end, probability):
    sensor = np.asarray(sensor_end, dtype='f8')
    applied = np.asarray(applied_end, dtype='f8')
    p = float(probability)
    if sensor.shape != (6,) or applied.shape != (6,) or not np.isfinite(np.r_[sensor,applied,p]).all() or not 0 <= p <= 1:
        raise ValueError("Expected two finite 6D endpoint hypotheses and a probability in [0,1]")
    return sensor+p*(applied-sensor)
