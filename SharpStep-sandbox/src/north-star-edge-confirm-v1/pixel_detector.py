"""Causal detector for prospective images; a single stateful base call per delivered RGB."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "north-star-edge-signal-v1"))
from edge import EdgeSignal


class _CaptureBase:
    def __init__(self, detector):
        self.detector = detector
        self.last = None
        self.calls = 0

    @property
    def track(self):
        return self.detector.track

    def __call__(self, rgb):
        self.last = self.detector(rgb)
        self.calls += 1
        return self.last


class PixelDetector:
    def __init__(self, threshold=None):
        if threshold is None:
            threshold = json.loads((ROOT / "threshold.json").read_text())["threshold"]
        self.edge = EdgeSignal(float(threshold))
        self.capture = _CaptureBase(self.edge.base)
        self.edge.base = self.capture

    def __call__(self, rgb):
        before = self.capture.calls
        result = self.edge(rgb)
        assert self.capture.calls == before + 1
        return {**self.capture.last, **result}
