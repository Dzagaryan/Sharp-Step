"""Measure whether chronological pose information matters for the centre RGB or only for the endpoints."""
import time
import numpy as np
import torch

from choice_cache import SEED
from choice_cohorts import mapping
from convergence_validation import compare
from data import read
from latent_study import ROOT, PROGRAMS, LatentExposure, Samples, Targets
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows

DEST = ROOT / 'path-order'
ARMS = ('path', 'full')
METRICS = ('center', 'ends', 'unordered_ends')


def register():
    path = DEST / 'registration.json'
    fixed = [HERE / 'latent_path_order.py', DEST / 'protocol.txt', ROOT / 'registration.json',
             ROOT / 'targets-registration.json', ROOT / 'validation/frames.csv']
    hashes = {str(f.relative_to(HERE)): digest(f) for f in fixed}
    if path.exists():
        if read(path) != hashes:
            raise ValueError('Direction diagnostic changed')
        return
    if list(DEST.glob('*/*.csv')):
        raise ValueError('Direction outcomes available before registration')
    save_json(path, hashes)


def reverse_path(packet):
    image, origin, motion, sensors, commands = packet
    if motion.ndim != 5 or motion.shape[1:3] != (2, 9):
        raise ValueError(f'Unexpected path tensor {motion.shape}')
    return image, origin, motion.flip(2), sensors, commands


def load_net(program, arm):
    path = ROOT / 'fits' / f'{program}-{arm}-{SEED}' / 'best.pt'
    net = LatentExposure().cuda().eval()
    net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return net, path


def errors(predictions, target, side_targets):
    center, pair = predictions
    center_error = (center.mul(255).round() - target).double().square().mean((1, 2, 3))
    pair = pair.mul(255).round()
    ordered = (pair - side_targets).double().square().mean((1, 2, 3, 4))
    swapped = (pair - side_targets.flip(1)).double().square().mean((1, 2, 3, 4))
    return dict(center=center_error.tolist(), ends=ordered.tolist(),
                unordered_ends=torch.minimum(ordered, swapped).tolist())


@torch.inference_mode()
def measure(program, arm, data, targets):
    dest = DEST / program
    file = dest / (arm + '.csv')
    weights, path = load_net(program, arm)
    endpoint_file = ROOT / 'endpoint-scores' / program / (arm + '.csv')
    check = rows(endpoint_file)
    expected = {(r['family'], r['route'], int(r['frame'])): r for r in check}
    if len(check) != len(expected) or len(check) != len(data.keys) or len(data.keys) != 1155:
        raise ValueError('Incomplete endpoint roster')
    records = []
    for start in range(0, len(data.keys), 3):
        keys = data.keys[start:start + 3]
        picks = [(*key, 0, 0) for key in keys]
        packet, anchor, ref = data.batch(picks, arm)
        side_targets = targets.batch(picks).mul(255).round()
        target = ref.mul(255).round()
        directions = {}
        for tag, inputs in (('native', packet), ('reverse', reverse_path(packet))):
            directions[tag] = errors(weights.views(inputs, anchor), target, side_targets)
        if start == 0:
            torch.testing.assert_close(reverse_path(reverse_path(packet))[2], packet[2], atol=0, rtol=0)
            rgb, _, _ = data.batch(picks, 'rgb')
            for original, reversed_output in zip(weights.views(rgb, anchor), weights.views(reverse_path(rgb), anchor), strict=True):
                torch.testing.assert_close(original, reversed_output, rtol=0, atol=0)
        for i, meta in enumerate(data.metadata(keys)):
            row = dict(meta)
            original = expected.pop((row['family'], row['route'], row['frame']))
            for tag, outcome in directions.items():
                for metric in METRICS:
                    row[f'{tag}_{metric}'] = outcome[metric][i]
            ref_mse = [float(original[k]) for k in ('center', 'ordered', 'reversed')]
            np.testing.assert_allclose([row['native_center'], row['native_ends'], row['native_unordered_ends']],
                                       [*ref_mse[:2], min(ref_mse[1:])], rtol=0, atol=1e-8)
            records.append(row)
    if expected:
        raise ValueError('Missing labels')
    save_json(dest / (arm + '-sources.json'), dict(weights=digest(path), reference=digest(endpoint_file)))
    write_rows(file, records)
    print(program, arm, len(records), flush=True)


def summarize():
    table = []
    for program in PROGRAMS:
        for arm in ARMS:
            file = DEST / program / (arm + '.csv')
            if not file.is_file():
                continue
            records = rows(file)
            for metric in METRICS:
                before, after = (mapping(records, f'{tag}_{metric}') for tag in ('reverse', 'native'))
                table.append(dict(program=program, arm=arm, output=metric,
                                  routes=len({k[1] for k in before}), **compare(before, after)))
    if table:
        write_rows(DEST / 'gains.csv', table)


def main():
    configure()
    register()
    data = Samples('validation')
    targets = Targets(data)
    for program in PROGRAMS:
        for arm in ARMS:
            if (DEST / program / (arm + '.csv')).is_file():
                continue
            reference = ROOT / 'endpoint-scores' / program / (arm + '.csv')
            while not reference.is_file():
                time.sleep(20)
            measure(program, arm, data, targets)
            summarize()
    from followup_jobs import publish
    publish()


if __name__ == '__main__':
    main()
