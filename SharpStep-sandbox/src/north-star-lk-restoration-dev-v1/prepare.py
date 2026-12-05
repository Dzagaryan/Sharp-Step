"""Prepare route-balanced paired 25-pixel patches only from the original TRAIN corpus."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT.parent / "north-star-window-train-v1"
sys.path[:0] = [str(ROOT.parents[1] / "restoration"), str(ROOT.parents[1])]
from evaluate_feature_tracks import reference_tracks, follow_tracks, grayscale

cv2.setNumThreads(1)


def patch(image, xy):
    return cv2.getRectSubPix(image, (25, 25), tuple(map(float, xy)))


def main():
    rng = np.random.default_rng(931056)
    train = json.loads((TRAIN/"design.json").read_text())["cases"]
    samples, labels, exposures, provenance = [], [], [], []
    for route in train:
        path = TRAIN/"cases"/(route["clip"]+".npz")
        with np.load(path) as source:
            frames = {k:source[k] for k in ("sharp", "raw2", "raw8", "photon2", "photon8")}
            gray = grayscale(frames["sharp"])
            truth, _, _ = reference_tracks(gray[0], source["depth"], source["position"], source["rotation"], max_depth=1.)
            tracked = truth[:, follow_tracks(gray, truth, 2.)[0][-1]] if truth.shape[1] else truth
            assert len(gray)==12 and route["split"]=="train"
            base = len(samples)
            for paired in (False, True):
                if paired and not tracked.shape[1]:
                    continue
                for _ in range(64):
                    i = int(rng.integers(11))
                    if paired:
                        j = int(rng.integers(tracked.shape[1]))
                        xy = tracked[i:i+2, j]
                    else:
                        xy = np.column_stack((rng.integers(13, 371, size=2), rng.integers(13, 203, size=2)))
                    ms = rng.choice([2,8], size=2)
                    pair = [[patch(frames[k][i+t], xy[t])
                             for k in (f"raw{ms[t]}",f"photon{ms[t]}","sharp")] for t in range(2)]
                    samples.append(pair)
                    exposures.append(ms)
                    labels.append((int(route["clip"]), int(paired)))
            provenance.append(dict(clip=route["clip"],seed=route["seed"],scene=route["scene_seed"],
                                   supported=tracked.shape[1],pairs=len(samples)-base))
    assert len(train)==40 and sum(r["supported"]>0 for r in provenance)==17
    arrays = {"patches":np.asarray(samples, dtype="u1"), "exposure":np.asarray(exposures, dtype="u1"),
              "label":np.asarray(labels, dtype="u1")}
    np.savez(ROOT/"patches.npz", **arrays)
    evidence = {k:hashlib.sha256(a.tobytes()).hexdigest() for k,a in arrays.items()}
    (ROOT/"train-sources.json").write_text(json.dumps(dict(routes=provenance, array_hashes=evidence),indent=2)+"\n")


if __name__=="__main__":
    main()
