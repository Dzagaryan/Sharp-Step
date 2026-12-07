"""Measure optical prediction error in the actual measurement subspace of a frozen RGB solver."""
import numpy as np
import torch

from calibrated_exposure import CalibratedExposure
from calibrated_exposure_study import ROOT as PRIOR
from choice_cache import SEED
from choice_cohorts import mapping
from choice_train import Samples
from convergence_validation import compare
from data import read
from local_shutter import COUNT, FINE, expand, fine_update
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows

ROOT = HERE / 'exposure-subspace'
RECIPES = ('exposure_aligned', 'exposure_rgb_loss')
ARMS = ('full', 'rgb')


def tiles(values):
    b, channels, height, width = values.shape
    blocks = values.reshape(b, channels // 3, 3, height // FINE, FINE, width // FINE, FINE)
    return blocks.permute(0, 3, 5, 1, 2, 4, 6).flatten(-3).double()


def component_errors(fields, errors):
    basis = tiles(fields)
    values = tiles(errors)
    gram = basis @ basis.transpose(-1, -2)
    moments = values @ basis.transpose(-1, -2)
    # Only small symmetric matrices leave the device. eigh handles rank-deficient or zero fields.
    weights = np.linalg.pinv(gram.cpu().numpy(), rcond=1e-12, hermitian=True)
    moments = moments.cpu().numpy()
    visible = ((moments @ weights) * moments).sum(-1).mean((1, 2)) / basis.shape[-1]
    total = values.square().mean((1, 2, 4)).cpu().numpy()
    if np.any(visible < -1e-9) or np.any(visible > total + 1e-8):
        raise ValueError('Projected energy outside the input norm')
    return total, visible


def verify():
    basis = torch.zeros(1, COUNT * 3, FINE, FINE, dtype=torch.float64)
    basis[:, 0, 0, 0] = 1
    basis[:, 3, 0, 0] = 2
    basis[:, 7, 0, 2] = 1
    vectors = torch.zeros(1, 6, FINE, FINE, dtype=torch.float64)
    vectors[:, 0, 0, 0] = 3
    vectors[:, 1, 0, 2] = 4
    vectors[:, 5, 0, 5] = 7
    total, seen = component_errors(basis, vectors)
    np.testing.assert_allclose(seen * 192, [[25, 0]], atol=1e-10)
    np.testing.assert_allclose(total * 192, [[25, 49]], atol=1e-10)
    _, empty = component_errors(torch.zeros_like(basis), vectors)
    np.testing.assert_array_equal(empty, np.zeros_like(empty))


@torch.inference_mode()
def measure(data, model, arm, mode):
    expected = rows(PRIOR / 'scores' / mode / (arm + '.csv'))
    check = {c: mapping([r for r in expected if r['condition'] == c], 'mse') for c in ('native','off')}
    forward = mapping(rows(PRIOR / 'forward' / mode / (arm + '.csv')), 'calibrated')
    records = []
    for off in range(0, len(data.keys), 3):
        keys = data.keys[off:off+3]
        packet, anchor, target = data.batch([(*key, 0, 0) for key in keys], arm)
        native, delta, _ = model.calibrate(packet, anchor)
        fields, prior, gain, penalty, blurred, optics = model.inputs(packet, anchor)
        required = optics.apply(target) - packet[0]
        total, seen = component_errors(blurred[:, 3:], 255 * torch.cat((required, required - delta), 1))
        obs = packet[0] - blurred[:, :3]
        images = {'native': native}
        for tag, residual in [('off', obs), ('matched', optics.apply(target) - blurred[:, :3])]:
            fitted = fine_update(residual, blurred[:, 3:], prior, penalty)
            coeff = prior + gain * 2 * ((fitted - prior) / 2).tanh()
            corrections = fields.unflatten(1, (COUNT, 3)) * expand(coeff, FINE).unsqueeze(2)
            images[tag] = (anchor + corrections.sum(1)).clamp(0, 1)
        mses = {k: (v.mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3)).tolist()
                for k, v in images.items()}
        for i, meta in enumerate(data.metadata(keys)):
            key = meta['family'], meta['route'], str(meta['frame'])
            for c in check:
                np.testing.assert_allclose(mses[c][i], check[c][key], rtol=0, atol=1e-8)
            np.testing.assert_allclose(total[i, 1], forward[key], rtol=2e-6)
            item = dict(meta)
            for j, stage in enumerate(('before','after')):
                item['total_'+stage] = total[i,j]
                item['seen_'+stage] = seen[i,j]
                item['unseen_'+stage] = total[i,j] - seen[i,j]
            records.append(dict(**item, **{c:v[i] for c,v in mses.items()}))
    return records


def main():
    configure()
    verify()
    files = [ROOT / 'protocol.txt', HERE / 'exposure_subspace.py', PRIOR / 'design.json',
             HERE / 'sharp-hypotheses/cache/validation/frames.csv']
    for mode in RECIPES:
        files += [PRIOR / 'fits' / f'{mode}-{arm}-{SEED}' / 'best.pt' for arm in ARMS]
    design = {str(f.relative_to(HERE)): digest(f) for f in files}
    lock = ROOT / 'design.json'
    if lock.is_file() and read(lock) != design:
        raise ValueError('The experiment registration changed')
    if not lock.is_file():
        save_json(lock, design)
    data = Samples('validation')
    roster = {(r['family'],r['route'],str(r['frame'])) for r in data.metadata(data.keys)}
    results = []
    for mode in RECIPES:
        for arm in ARMS:
            dest = ROOT / 'frames' / mode / (arm+'.csv')
            if not dest.is_file():
                model = CalibratedExposure(mode).cuda().eval()
                model.load_state_dict(torch.load(PRIOR/'fits'/f'{mode}-{arm}-{SEED}'/'best.pt', weights_only=True))
                write_rows(dest, measure(data, model, arm, mode))
            rec = rows(dest)
            if set(mapping(rec, 'native')) != roster or len(rec) != 1155:
                raise ValueError('Incomplete development roster')
            for before, after in [('total_before','total_after'), ('seen_before','seen_after'),
                                  ('unseen_before','unseen_after'), ('off','native'), ('off','matched')]:
                results.append(dict(model=mode, arm=arm, before=before, after=after,
                                    **compare(mapping(rec, before), mapping(rec, after))))
            write_rows(ROOT/'effects.csv', results)
            print(mode, arm, 'completed', flush=True)


if __name__ == '__main__':
    main()
