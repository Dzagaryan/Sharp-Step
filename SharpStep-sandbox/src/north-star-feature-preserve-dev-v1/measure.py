"""Measure four causal operators on all fixed TRAIN archive windows."""
from pathlib import Path
import csv
import json
import sys

import cv2
import numpy as np

from filters import preserve_corners, wiener3

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
PROJECT = RUNS.parent
TRAIN = RUNS / 'north-star-window-train-v1'
LEGACY = RUNS / 'north-star-window-learned-v1'
sys.path[:0] = [str(RUNS/'north-star-window-bound-v1'),str(PROJECT/'control_gs'),str(PROJECT/'restoration'),str(PROJECT)]
from photon_restore import filter_rgb
from evaluate_feature_tracks import grayscale, reference_tracks, follow_tracks

cv2.setNumThreads(1)
LIGHT = 1000
NAMES = ('raw', 'W5', 'W3', 'Corner')
METRICS = ('epe', 'retention', 'full', 'crop')


def psnr(pixels, sharp):
    err = (pixels.astype('f4') - sharp) ** 2
    return [float((10 * np.log10(255.**2 / region.mean(axis=(1, 2, 3), dtype='f8'))).mean())
            for region in (err, err[:, 8:-8, 8:-8])]


def one(spec):
    key = spec['clip']
    case = TRAIN / 'cases' / (key + '.npz')
    reference = json.loads((LEGACY / 'train-scores' / (key + '.json')).read_text())
    result = []
    with np.load(case) as file:
        sharp = file['sharp']
        gs = grayscale(sharp)
        np.testing.assert_array_equal(spec['frame_id'], file['frame_id'])
        assert len(gs) == 12
        truth, n, _ = reference_tracks(gs[0], file['depth'], file['position'], file['rotation'], max_depth=1.)
        eligible = follow_tracks(gs, truth, 2.)[0][-1] if truth.shape[1] else np.empty(0, bool)
        assert (n, truth.shape[1], int(eligible.sum())) == (reference['detected'], reference['geometric'], reference['eligible'])
        for ms in (2, 8):
            raw = file['raw' + str(ms)]
            w5 = np.stack([filter_rgb(f, LIGHT, ms) for f in raw])
            np.testing.assert_array_equal(w5, file['photon' + str(ms)])
            data = {'raw':raw, 'W5':w5, 'W3':np.stack([wiener3(f, LIGHT, ms) for f in raw]),
                    'Corner':np.stack([preserve_corners(f, p, LIGHT, ms) for f, p in zip(raw, w5, strict=True)])}
            assert tuple(data) == NAMES
            for name, pixels in data.items():
                full, crop = psnr(pixels, sharp)
                epe = keep = None
                if eligible.any():
                    live, errs = follow_tracks(grayscale(pixels), truth, 2.)
                    epe = float(np.clip(np.nan_to_num(errs[-1,eligible]/2., nan=2.), 0, 2).mean(dtype='f8'))
                    keep = float(live[-1,eligible].mean())
                if name in ('raw','W5'):
                    stored = reference['reference'][('raw' if name == 'raw' else 'photon') + str(ms)]
                    for actual,old in zip([epe,keep,full,crop], stored, strict=True):
                        assert (actual is None and old is None) or abs(actual-old) < 1.e-9,(key,ms,name,actual,old)
                result.append(dict(route=key,ms=ms,method=name,detected=int(n),geometric=truth.shape[1],
                                   eligible=int(eligible.sum()),epe=epe,retention=keep,full=full,crop=crop))
    return result


def main():
    design = json.loads((TRAIN/'design.json').read_text())['cases']
    assert len({d['trajectory_group_id'] for d in design}) == len(design) == 40
    assert all(d['split']=='train' for d in design)
    rows = []
    for spec in design:
        rows.extend(one(spec))
    with (HERE/'per-route-exposure.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=tuple(rows[0]))
        out.writeheader()
        out.writerows(rows)


if __name__ == '__main__':
    main()
