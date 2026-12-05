"""Pixel-only extension for a previously tracked green panel at the image boundary."""

import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "north-star-visual-stop-mixture-v1"))
from mixture import MixtureDetector

APERTURES = ((3, 3), (5, 3), (3, 5), (5, 5), (3, 9), (9, 3))


class EdgeSignal:
    def __init__(self, threshold):
        self.base = MixtureDetector()
        self.threshold = threshold
        self.anchor = None
        self.velocity = np.zeros(2)
        self.frame = -1

    def __call__(self, rgb):
        self.frame += 1
        old = self.base(rgb)
        label = old["decision"]
        if label == "go" and self.base.track is not None:
            x, y, mask = self.base.track
            h, w = mask.shape
            center = np.array([x + w / 2, y + h / 2])
            if self.anchor is not None:
                j, previous, _ = self.anchor
                self.velocity = np.clip((center - previous) / (self.frame - j), -12, 12)
            self.anchor = (self.frame, center, (x, y, w, h))
        score = 0.0
        if label == "unknown" and self.anchor is not None:
            j, center, (x, y, w, h) = self.anchor
            age = self.frame - j
            H, W = rgb.shape[:2]
            if 1 <= age <= 4 and min(x, y, W - x - w, H - y - h) <= 18:
                shift = self.velocity * age
                x0 = int(max(0, min(x, x + shift[0]) - 12 * age))
                x1 = int(min(W, max(x + w, x + w + shift[0]) + 12 * age))
                y0 = int(max(0, min(y, y + shift[1]) - 12 * age))
                y1 = int(min(H, max(y + h, y + h + shift[1]) + 12 * age))
                patch = rgb[y0:y1, x0:x1].astype("f4")
                sampled = rgb[::8, ::8].astype("f4")
                s = sampled[..., 0] - sampled[..., 2]
                # Median absolute deviation is estimated from the current RGB; scene colors are sparse.
                noise = max(2.0, float(np.median(abs(s - np.median(s)))) / 0.67448975)
                red = patch[..., 0] - patch[..., 2]
                chroma = red + patch[..., 1] - patch[..., 2]
                for dx, dy in APERTURES:
                    n = dx * dy
                    a = cv2.boxFilter(
                        red,
                        -1,
                        (dx, dy),
                        normalize=False,
                        borderType=cv2.BORDER_CONSTANT,
                    )
                    b = cv2.boxFilter(
                        chroma,
                        -1,
                        (dx, dy),
                        normalize=False,
                        borderType=cv2.BORDER_CONSTANT,
                    )
                    support = (b >= 25 * n) & (a >= 0.10 * b)
                    if support.any():
                        score = max(
                            score, float(np.max(a[support]) / (np.sqrt(n) * noise))
                        )
        return dict(
            base=label,
            score=score,
            decision="stop" if score > self.threshold else label,
            anchor_frame=self.anchor[0] if self.anchor else None,
        )
