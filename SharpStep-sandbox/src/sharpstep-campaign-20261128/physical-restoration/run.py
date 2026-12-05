"""Evaluate frozen restoration on the same left and right recorded Go2-W frames."""
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
sys.path.insert(0, str(CAMPAIGN / "physical-bridge"))
from video import CACHE, load
from octosense_replay import rectify, score_stereo, stream_frames
from octosense_read import read_protocol
sys.path.insert(0, str(CAMPAIGN / "photon-first"))
from noisy_rgb import NoisyRGBRestorer, cal

SLOTS = np.arange(0, 480, 10)
ARMS = ("unprocessed", "photon", "first_blind")


def archived_raw(ride):
    if ride == "calibration":
        labels = np.load(CAMPAIGN / "physical-capture/stereo_matches.npy")
    else:
        labels = np.stack([np.load(CAMPAIGN / f"physical-bridge/long-stereo-{i}.npy") for i in range(6)])
    assert labels.shape == (6, 480, 3)
    return labels[:, SLOTS, 1]


def capture(ride):
    data, blocks, _ = load(ride)
    assert len(blocks) == 6
    width_height, _, _ = rectify(data)
    target = CACHE / ("short" if ride == "calibration" else "long")
    output = HERE / "observations"
    output.mkdir(exist_ok=True)
    for side, idx in (("left", 0), ("right", 1)):
        path = target / f"img_{side}.mp4"
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == read_protocol()[ride][f"img_{side}_sha256"]
        ids = [block.rgb_idx[idx][SLOTS, 1] for block in blocks]
        with closing(stream_frames(path, width_height, ids)) as frames:
            for b, indices in enumerate(ids):
                imgs = np.stack([next(frames) for _ in SLOTS])
                np.savez_compressed(output / f"{ride}-{side}-{b}.npz", ids=indices,
                                    times=data[f"{side}_t"][indices], gray=imgs)
            assert next(frames, None) is None
        print("decoded", ride, side, flush=True)


def process(gray, net):
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    photon = cv2.cvtColor(cal.base_rgb(rgb, True), cv2.COLOR_RGB2GRAY)
    restored = cv2.cvtColor(net(rgb), cv2.COLOR_RGB2GRAY)
    return gray, photon, restored


def score(ride, blocks_to_do):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    net = NoisyRGBRestorer()
    data, blocks, _ = load(ride)
    size, maps, direction = rectify(data)
    orb = cv2.ORB_create(nfeatures=300)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    labels = archived_raw(ride)
    out = HERE / "scores"
    out.mkdir(exist_ok=True)
    for b in blocks_to_do:
        cams = []
        for side in ("left","right"):
            with np.load(HERE / "observations" / f"{ride}-{side}-{b}.npz") as archive:
                cams.append(dict(archive))
        rows=[]
        for j, slot in enumerate(SLOTS):
            ims = [process(cam["gray"][j], net) for cam in cams]
            values = {}
            for arm, left, right in zip(ARMS, *ims, strict=True):
                values[arm] = score_stereo(cv2.remap(left, *maps[0], cv2.INTER_LINEAR),
                                           cv2.remap(right, *maps[1], cv2.INTER_LINEAR), orb, matcher, direction)
            if values["unprocessed"] != labels[b, j]:
                raise ValueError(f"RAW mismatch {ride} {b} {slot}: {values['unprocessed']} vs {labels[b,j]}")
            rows.append(dict(ride=ride,block=b,block_s=blocks[b].start_s,slot=int(slot),candidate=1,
                             left_id=int(cams[0]["ids"][j]),right_id=int(cams[1]["ids"][j]),
                             left_s=float(cams[0]["times"][j]),right_s=float(cams[1]["times"][j]),
                             archive=int(labels[b,j]),**values))
        path = out / f"{ride}-{b}.csv"
        with path.with_suffix(".tmp").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        path.with_suffix(".tmp").replace(path)
        print("scored", ride, b, len(rows), size, flush=True)


if __name__ == "__main__":
    stage, ride, *block_numbers = sys.argv[1:]
    if stage == "capture":
        capture(ride)
    elif stage == "score":
        score(ride, [int(i) for i in block_numbers] if block_numbers else range(6))
    else:
        raise SystemExit("Expected capture or score")
