import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
LIVE = ROOT.parent / "north-star-window-live-v1"
sys.path[:0] = [str(LIVE), str(ROOT.parents[1]), str(ROOT.parents[1] / "control_gs")]
from independent_audit import independent_noise, sha, read
from optical import LampWorld, to_uint8
from photon_restore import filter_rgb

OFF = (np.arange(24) + 0.5) / 24 - 0.5
cv2.setNumThreads(1)


def write(p, obj):
    p.write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda v: v.item()) + "\n"
    )


def acquire(world, seed, i, ms, times, xyz, rots):
    lin, _, _ = world.acquire(times, xyz, rots)
    return independent_noise(lin, seed, i, ms)
