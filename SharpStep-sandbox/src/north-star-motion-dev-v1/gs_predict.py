"""Apply frozen archival motion predictors on every GS20 corpus frame."""
import argparse
import json
from pathlib import Path

import numpy as np
from evaluate import HERE, RUNS, SPAN, streams, features, predict, truth, errors

PACKAGE = RUNS / 'go2-gs-corpus-v1'
OUT = HERE / 'gs-predictions'
KEYS = ('S_joint', 'C_joint')


def make(clip, condition, output):
    p = PACKAGE / 'motion' / f'{clip}.npz'
    # Old archive has one axis for branch. The new corpus has one rollout per file.
    with np.load(p, allow_pickle=False) as npz:
        z = {k: npz[k][None] if npz[k].ndim >= 2 else npz[k] for k in npz}
    center = z['reference_s']
    ready = center + .010
    channels = streams(z, 0, condition)
    history_lags = dict(imu=.2, stance=.12, joint=.12, cmd=.2, target=.12)
    valid = ready >= max(arrival[0] + history_lags[name] for name, (arrival, _, _) in channels.items()) - 1e-12
    matrices, prior = features(channels, ready[valid])
    pose = truth(z, 0, center)
    record = dict(ref_s=center, frame_id=np.arange(len(center), dtype=np.int32), history_valid=valid,
                  relative_time_s=SPAN, ready_s=ready)
    full = np.zeros_like(pose, dtype=np.float32)
    full[valid] = prior
    record['gyro'] = full
    for method in KEYS:
        with np.load(HERE / f'model-{condition}-{method}.npz') as model:
            full = np.zeros_like(pose, dtype=np.float32)
            full[valid] = predict(model, matrices[method], prior)
            record[method] = full
    output.mkdir(parents=True, exist_ok=True)
    temp = output / f'{clip}.partial'
    with temp.open('wb') as f:
        np.savez_compressed(f, **record)
    temp.replace(output / f'{clip}.npz')
    return {key: errors(record[key], pose) for key in ('gyro', *KEYS)}, int(valid.sum())


def apply(split='train', condition='nominal'):
    output = OUT if condition == 'nominal' else HERE / f'gs-predictions-{condition}'
    specs = json.loads((PACKAGE / 'design.json').read_text())['clips']
    scores = {}
    avail = {}
    for spec in specs:
        clip = spec['clip_id']
        if spec['split'] == split and (PACKAGE / 'motion' / f'{clip}.json').is_file():
            scores[clip], avail[clip] = make(clip, condition, output)
    if not scores:
        return
    metrics = {key: {name: float(np.mean([v[key][name] for v in scores.values()])) for name in next(iter(scores.values()))[key]} for key in ('gyro', *KEYS)}
    native = {key: 2 * vals['proj_rmse_px_1.0m'] for key, vals in metrics.items()}
    result = dict(split=split, condition=condition, by_clip=scores, valid_frames=avail, mean_metrics_archival_192=metrics,
                  native_384_projection_rmse_at_1m_px=native,
                  zero_motion_startup='Each estimator receives zero motion in all frames until complete history becomes available. All 150 frames per clip scored.')
    path = HERE / f'gs-{split}-geometry-{condition}.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(split, condition, len(scores), native)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['train', 'validation', 'test'])
    parser.add_argument('--condition', choices=['absent', 'nominal', 'fast'], default='nominal')
    args = parser.parse_args()
    apply(args.split, args.condition)
