"""Проверка до новой серии на исходных нейтральных изображениях и известных цветах."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from event_override import EventOverride, detect_event

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "north-star-wide-adc-servo-integration-dev-v1" / "cases"


def calibrate():
    cv2.setNumThreads(1)
    paths = sorted(OLD.glob("*/vision/frames.npz"))
    assert len(paths) == 12
    sources = {}
    patch_base = None
    for path in paths:
        with np.load(path) as source:
            counts = {}
            for field in ("raw", "enhanced"):
                stack = source[field]
                assert stack.shape == (72, 216, 384, 3)
                counts[field] = dict(Counter(detect_event(rgb) or "unknown" for rgb in stack))
                if patch_base is None:
                    patch_base = stack[0].copy()
        sources[path.parents[1].name] = dict(counts=counts, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    red = (225, 35, 35)
    green = (35, 225, 35)
    patches = {"red": (red, None), "green": (green, None), "indeterminate": (red, green),
               "orange": ((230, 140, 30), None)}
    synthetic = {}
    for name, (first, second) in patches.items():
        image = patch_base.copy()
        image[15:30, 10:40] = first
        if second is not None:
            image[15:30, 60:90] = second
        predicted = detect_event(image)
        assert predicted == (name if name in ("red", "green") else None)
        synthetic[name] = predicted
    for name, yaw in (("red", -.30), ("green", .30)):
        trigger = EventOverride()
        ticks = [(4, 3, None), (5, 4, name), (6, None, None), (7, 5, name), (8, 5, name)]
        values = [trigger.step(tick, index, sign, .17) for tick, index, sign in ticks]
        assert values == [(.17, False), (yaw, True), (yaw, True), (.17, False), (.17, False)]
    return dict(old_neutral=sources, synthetic_patches=synthetic, sign_and_two_ticks_verified=True)


if __name__ == "__main__":
    print(json.dumps(calibrate(), ensure_ascii=False, indent=2, sort_keys=True))
