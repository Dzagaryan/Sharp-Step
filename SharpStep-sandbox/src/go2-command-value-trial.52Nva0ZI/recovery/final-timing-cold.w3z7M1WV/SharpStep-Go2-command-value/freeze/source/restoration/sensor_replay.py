"""Causal sensor and controller histories with separately tracked measurement and arrival times."""

from dataclasses import dataclass

import numpy as np


IMU_LAGS_MS = np.array([200, 150, 100, 75, 50, 25, 0])
COMMAND_LAGS_MS = np.array([100, 50, 25, 0])


@dataclass(frozen=True)
class SensorCondition:
    rate_hz: int
    delay_ms: float = 0
    offset_ms: float = 0
    noise_fraction: float = 0
    bias_fraction: float = 0
    drop_fraction: float = 0
    outage_ms: tuple[float, float] | None = None

    def stream(self, time, imu, scale, rng):
        """Generate a degraded stream. Scale comes only from training IMU."""
        base_rate = int(round(1 / np.median(np.diff(time))))
        if self.rate_hz <= 0 or base_rate % self.rate_hz:
            raise ValueError(f"{self.rate_hz} Hz must divide the source rate {base_rate} Hz")
        if not 0 <= self.drop_fraction <= 1 or min(self.delay_ms, self.noise_fraction, self.bias_fraction) < 0:
            raise ValueError("Unsupported sensor corruption settings")
        ratio = base_rate // self.rate_hz
        index = np.arange(rng.integers(ratio), len(time), ratio)
        received = rng.random(len(index)) >= self.drop_fraction
        if self.outage_ms is not None:
            start, stop = np.asarray(self.outage_ms) / 1000
            received &= (time[index] < start) | (time[index] >= stop)
        index = index[received]
        measured = time[index]
        signal = imu[index].astype(np.float32)
        signal += (rng.standard_normal(signal.shape) * self.noise_fraction
                   + rng.standard_normal(signal.shape[1]) * self.bias_fraction) * scale
        return SensorStream(signal, measured, measured + self.offset_ms / 1000, measured + self.delay_ms / 1000)


@dataclass(frozen=True)
class SensorStream:
    signal: np.ndarray
    measured_s: np.ndarray
    reported_s: np.ndarray
    delivered_s: np.ndarray

    def history(self, decision_s, lags_ms):
        """Return sensor features, reported sample age, and availability in each history slot."""
        queries = decision_s[:, None] - np.asarray(lags_ms) / 1000
        index = np.searchsorted(self.delivered_s, queries + 1e-10, side="right") - 1
        valid = index >= 0
        features = np.zeros((*index.shape, self.signal.shape[-1] + 2), dtype=np.float32)
        selected = index[valid]
        if np.any(self.delivered_s[selected] > queries[valid] + 1e-10):
            raise AssertionError("Selected a sensor sample before delivery")
        features[valid, :-2] = self.signal[selected]
        features[valid, -2] = queries[valid] - self.reported_s[selected]
        features[..., -1] = valid
        return features

    def wait_for_sample(self, ready_s, max_extra_ms):
        """Wait for the first measurement timestamped at or after scan completion, within the deadline."""
        if max_extra_ms < 0:
            raise ValueError("Wait budget must be nonnegative")
        latest = ready_s + max_extra_ms / 1000
        first = np.searchsorted(self.measured_s, ready_s - 1e-10)
        eligible = first < len(self.measured_s)
        latest[eligible] = np.minimum(latest[eligible], self.delivered_s[first[eligible]])
        return np.maximum(latest, ready_s)


def command_history(time, commands, controller_dt_s, decision_s, shift_s=0):
    """Commands have immediate delivery at controller ticks in this platform replay."""
    step = round(controller_dt_s / np.median(np.diff(time)))
    if step < 1 or not np.isclose(step * np.median(np.diff(time)), controller_dt_s):
        raise ValueError("Command emission cadence must be present in the source grid")
    if shift_s < 0:
        raise ValueError("Shift controls must not look ahead")
    issued = time[::step]
    stream = SensorStream(commands[::step], issued, issued, issued)
    return stream.history(decision_s - shift_s, COMMAND_LAGS_MS)
