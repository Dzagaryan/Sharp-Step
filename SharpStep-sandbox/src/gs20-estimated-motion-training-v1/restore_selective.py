"""Apply the measured GS20 bypass and trained decoder to a pair of stream frames."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from study import HERE, SEEDS, cal, load_model


def mean_rgb_change(current, previous):
    return float(np.abs(current.astype("i2")-previous).mean())


class SelectiveRestorer:
    def __init__(self, source="command", seed=6119):
        if source not in ("sensor","command") or seed not in SEEDS:
            raise ValueError("Use a fitted motion source and training seed.")
        tag = f"mixed-{seed}"
        self.net = load_model(HERE/f"{tag}.pt")
        with (HERE/"strength.pkl").open("rb") as f:
            self.reg = pickle.load(f)[tag]
        self.threshold = json.loads((HERE/"gate-validation.json").read_text())["threshold"][source]

    def restore(self, current, previous, trajectory):
        if current.shape != (216,384,3) or current.dtype != np.uint8:
            raise ValueError("Expected a 216 by 384 uint8 RGB frame.")
        if previous is None:
            return current, False
        if previous.shape != current.shape or previous.dtype != current.dtype:
            raise ValueError("The previous RGB frame must match the current frame format.")
        if mean_rgb_change(current,previous) <= self.threshold:
            return current, False
        if trajectory.shape != (5,6) or not np.isfinite(trajectory).all():
            raise ValueError("Expected five finite center-relative camera poses.")
        return cal.apply(self.net,self.reg,current,trajectory,False), True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current",type=Path)
    parser.add_argument("trajectory",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--previous",type=Path)
    parser.add_argument("--source",choices=["sensor","command"],default="command")
    parser.add_argument("--seed",type=int,choices=SEEDS,default=6119)
    args = parser.parse_args()
    model = SelectiveRestorer(args.source,args.seed)
    previous = np.load(args.previous,allow_pickle=False) if args.previous else None
    image,used = model.restore(np.load(args.current,allow_pickle=False),previous,
                               np.load(args.trajectory,allow_pickle=False))
    np.save(args.output,image,allow_pickle=False)
    print("corrected" if used else "original")
