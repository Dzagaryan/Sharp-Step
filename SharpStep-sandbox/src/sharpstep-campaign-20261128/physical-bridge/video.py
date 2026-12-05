"""Registered candidate times and unchanged rectified stereo metric on the second ride."""
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / "cache/octosense"
sys.path.insert(0, str(ROOT))
from octosense_replay import Block, batch_scores, nearest

N = 480
ORDER = np.array([1, 0, 2])


def load(ride):
    with np.load(CACHE / f"{ride}-channels/channels.npz") as z:
        data = dict(z)
    lt, rt = data["left_t"], data["right_t"]
    if ride == "calibration":
        starts = list(range(1, 92, 18))
    else:
        fractions = (.04, .20, .36, .52, .68, .84)
        starts = [int((lt[-1]-lt[0]-16)*f) for f in fractions]
        assert starts == [31,159,286,414,541,669]
    ids = 10*np.arange(N)//3
    blocks, schedules = [], []
    for b, start in enumerate(starts):
        i0 = nearest(lt, lt[0]+start)
        li = i0 + ids[:,None] + np.arange(3)
        times = lt[li]
        nominal = lt[0]+start + .010*(ids[:,None]+np.arange(3))
        ri = nearest(rt,times)
        assert np.max(np.abs(times-nominal)) < .003
        assert np.max(np.abs(rt[ri]-times)) < .002
        blocks.append(Block(b,start,np.empty(0),(li,ri),times))
        schedules.append(nominal)
    return data, blocks, np.stack(schedules)


def main():
    data, blocks, _ = load("holdout")
    cv2.setNumThreads(1)
    for b,(labels,_) in enumerate(batch_scores(data,blocks,CACHE/"long","holdout")):
        np.save(HERE/f"long-stereo-{b}.npy",labels,allow_pickle=False)
    assert len(blocks)==6


if __name__ == "__main__":
    main()
