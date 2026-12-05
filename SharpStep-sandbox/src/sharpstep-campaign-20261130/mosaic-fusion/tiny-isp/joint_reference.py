"""Estimate accepted command error against the same actor driven by an ideal timely landmark."""
import json
import sys
import numpy as np
import torch

from layout import BASE, CASES, D, LEVELS

sys.path.append(str(BASE / 'deadline-optics'))
from replay import actor


def main():
    torch.set_num_threads(1)
    model = actor()
    modes = ['bilinear', 'mhc', 'wiener', 'reg5edge']
    samples = np.random.default_rng(625813).integers(len(CASES), size=(12000, len(CASES)))
    result = {}
    for light, ms in LEVELS:
        errors = []
        n = 0
        for key in CASES:
            windows = []
            with np.load(D / 'actors' / (key + '.npz')) as sim:
                for start in [38, 98]:
                    traces = [json.loads((D / 'outcomes' / key / f'{start}-{light}-{m}.json').read_text()) for m in modes]
                    rec = traces[0]
                    with np.load(D.parent / 'confirm/images' / key / f'{start}.npz') as raw:
                        centers = raw['centers']
                    times = np.array([r['nominal'] - rec['motor'][0]['nominal'] for r in rec['motor']]) * 1e-9
                    begin = np.floor(centers[0] * 50) / 50 - .020
                    times += begin
                    ix = np.searchsorted(sim['time'], times - 1e-6)
                    assert np.max(abs(sim['time'][ix] - times)) < 1e-5
                    releases = centers + (ms / 2 + 2) / 1000
                    use = (times >= releases[0] - 1e-10) & (times <= centers[-1] + 1/30 + 1e-10)
                    assert all(len(z['motor']) == len(times) for z in traces)
                    ideal = []
                    previous = None
                    for j, t in enumerate(times):
                        x = sim['obs'][ix[j]].copy()
                        valid = [i for i in np.flatnonzero(releases <= t + 1e-10) if rec['frames'][i]['visible']]
                        if valid:
                            u = rec['frames'][valid[-1]]['truth'][0]
                            x[11] = np.clip(-2.4 * (u - 191.5) / 276, -.7, .7)
                        if previous is not None:
                            x[36:48] = previous
                        with torch.inference_mode():
                            previous = model(torch.from_numpy(x)[None])[0].numpy()
                        ideal.append((previous * sim['scale'] + sim['offset'])[sim['order']])
                    ideal = np.asarray(ideal)[use]
                    row = []
                    for z in traces:
                        observed = np.asarray([r['joints'] for r in z['motor']])[use]
                        err = np.sqrt(np.mean((observed - ideal) ** 2, axis=1))
                        row.append(float(np.mean(err)))
                    n += np.sum(use)
                    windows.append(row)
            errors.append(np.mean(windows, axis=0))
        errors = np.asarray(errors)
        reduction = errors[:, :3] - errors[:, 3:4]
        lo, hi = np.quantile(reduction[samples].mean(1), [.025, .975], axis=0)
        result[str(light)] = {'evaluated_ticks_per_mode': int(n),
                             'rms_rad': dict(zip(modes, np.mean(errors, axis=0))),
                             'reduction_rad': {m: {'point': v, 'lo': l, 'hi': h} for m, v, l, h in zip(modes[:3], reduction.mean(0), lo, hi)},
                             'family_rms_rad': dict(zip(CASES, errors.tolist()))}
    (D / 'joint-reference.json').write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
