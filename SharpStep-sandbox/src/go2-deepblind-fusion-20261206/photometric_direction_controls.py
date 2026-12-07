"""Estimate which part of the privileged pixel correction actually needs the right robot packet."""
import numpy as np
import torch

from choice_cohorts import mapping
from choice_train import Samples, get_donors
from convergence_validation import compare
from data import read
from photometric_gate_bound import coefficients
from photometric_integral import EPS, PhotometricIntegral, relative_mean
from photometric_study import ROOT, SEED
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows

DEST = ROOT / 'direction-controls'
PROGRAM = 'center_ratio'


def motion_donors(data):
    labels = {(r['route'], int(r['frame'])): r for r in rows(HERE / 'groups/maneuvers-development.csv')}
    metadata = {k: m for k, m in zip(data.keys, data.metadata(data.keys), strict=True)}
    lengths = {k: float(labels[m['route'], int(m['frame'])]['length_px']) for k, m in metadata.items()}
    donors = {}
    manifest = []
    cmd = get_donors(data)
    for k, m in metadata.items():
        others = (j for j in data.keys if metadata[j]['family'] != m['family'])
        j = min(others, key=lambda x: (abs(lengths[k] - lengths[x]), x))
        donors[k] = j
        c = cmd[k]
        if metadata[c]['family'] == m['family'] or min(lengths[k], lengths[j]) < 4.37:
            raise ValueError('Invalid donor family or motion stratum')
        manifest.append(dict(**m, length=lengths[k], donor_route=metadata[j]['route'], donor_frame=metadata[j]['frame'],
                             donor_length=lengths[j], command_route=metadata[c]['route'], command_frame=metadata[c]['frame']))
    write_rows(DEST / 'donors.csv', manifest)
    return donors, cmd


def mse(image, target):
    return (image.clamp(0, 1).mul(255).round() - target.mul(255).round()).double().square().mean((1, 2, 3)).tolist()


@torch.inference_mode()
def run():
    configure()
    weights = {a: ROOT / 'fits' / f'{PROGRAM}-{a}-{SEED}' / 'best.pt' for a in ('full', 'rgb')}
    files = [*weights.values(), DEST / 'protocol.txt', HERE / 'photometric_direction_controls.py',
             ROOT / 'gate-diagnostic' / f'{PROGRAM}.csv', HERE / 'groups/maneuvers-development.csv']
    lock = {str(f.relative_to(HERE)): digest(f) for f in files}
    existing = DEST / 'design.json'
    if existing.exists() and read(existing) != lock:
        raise ValueError('Photometric direction control design changed')
    save_json(existing, lock)
    data = Samples('validation')
    donors, commands = motion_donors(data)
    models = {}
    for arm, path in weights.items():
        models[arm] = PhotometricIntegral().cuda().eval()
        models[arm].load_state_dict(torch.load(path, weights_only=True, map_location='cuda'))
    record = []
    for off in range(0, len(data.keys), 3):
        keys = data.keys[off:off+3]
        picks = [(*k, 0, 0) for k in keys]
        packet, anchor, target = data.batch(picks, 'full')
        image, origin, motion, sensors, controller = packet
        other = data.batch([(*donors[k], 0, 0) for k in keys], 'full')[0]
        other_commands = torch.as_tensor(np.asarray([data.data.commands[commands[k][0]][commands[k][1]] for k in keys]),
                                         device=controller.device)
        identity = torch.eye(3, device=motion.device, dtype=motion.dtype).expand_as(motion)
        packets = {
            'aligned': ('full', packet),
            'foreign_packet': ('full', (image, origin, *other[2:])),
            'foreign_commands': ('full', (image, origin, motion, sensors, other_commands)),
            'rgb_model': ('rgb', (image, origin, identity, torch.zeros_like(sensors), torch.zeros_like(controller))),
        }
        delta = image - anchor
        directions = {'image_difference': delta, 'gray_difference': torch.linalg.vector_norm(delta, dim=1, keepdim=True).expand_as(delta) / np.sqrt(3)}
        outputs = {'anchor': anchor}
        for name, (arm, contents) in packets.items():
            restored, logs = models[arm].restore(contents, anchor)
            outputs[name + '_working'] = restored
            directions[name] = (image + EPS) / relative_mean(logs) - EPS - anchor
        for name, direction in directions.items():
            weight = coefficients(direction, target-anchor, (1,))
            outputs[name + '_oracle'] = anchor + weight * direction
        meta = data.metadata(keys)
        for tag, out in outputs.items():
            for m, error in zip(meta, mse(out, target), strict=True):
                m[tag] = error
        record.extend(meta)
    if len(record) != 1155 or len({r['family'] for r in record}) != 6:
        raise ValueError('Incomplete validation population')
    known = rows(ROOT / 'gate-diagnostic' / f'{PROGRAM}.csv')
    for actual, ref in [('aligned_working', 'native'), ('aligned_oracle', 'known_pixel_signed'), ('anchor', 'anchor')]:
        check(record, actual, known, ref)
    known_rgb = [r for r in rows(ROOT / 'scores' / PROGRAM / 'rgb.csv') if r['condition'] == 'native']
    check(record, 'rgb_model_working', known_rgb, 'mse')
    write_rows(DEST / 'frames.csv', record)
    records = rows(DEST / 'frames.csv')
    pairs = [(f'{n}_{s}', f'aligned_{s}') for n in ('rgb_model', 'foreign_packet', 'foreign_commands') for s in ('working', 'oracle')]
    pairs += [(n + '_oracle', 'aligned_oracle') for n in ('image_difference', 'gray_difference')]
    pairs += [('anchor', n + '_oracle') for n in directions]
    estimates = [dict(before=b, after=a, **compare(mapping(records, b), mapping(records, a))) for b, a in pairs]
    write_rows(DEST / 'gains.csv', estimates)


def check(records, field, baseline, reference):
    actual = {(r['route'], int(r['frame'])): r[field] for r in records}
    expected = {(r['route'], int(r['frame'])): float(r[reference]) for r in baseline}
    if actual.keys() != expected.keys():
        raise ValueError('Frame roster differs from reproduced experiment')
    np.testing.assert_allclose([actual[k] for k in expected], list(expected.values()), rtol=0, atol=1e-8)


if __name__ == '__main__':
    run()
