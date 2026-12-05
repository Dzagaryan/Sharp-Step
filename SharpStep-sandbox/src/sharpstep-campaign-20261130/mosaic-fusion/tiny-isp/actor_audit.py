"""Reproduce the native observation to motor conversion across all reserved rollouts."""
import hashlib
import json
import sys
import numpy as np
import torch

from layout import BASE, CASES, D

sys.path.append(str(BASE / 'deadline-optics'))
from replay import actor


def main():
    torch.set_num_threads(1)
    model = actor()
    cases = []
    for key in CASES:
        with np.load(D / 'actors' / (key + '.npz')) as archive, torch.inference_mode():
            obs = archive['obs']
            recorded = archive['actions']
            assert obs.shape == (len(recorded), 235)
            predicted = model(torch.from_numpy(obs)).numpy()
            joints = (predicted * archive['scale'] + archive['offset'])[:, archive['order']]
            errors = {
                'actor': float(np.max(np.abs(predicted - recorded))),
                'previous_action': float(np.max(np.abs(obs[1:, 36:48] - recorded[:-1]))),
                'joints_rad': float(np.max(np.abs(joints - archive['joint']))),
            }
            assert errors['actor'] < 2e-5 and errors['joints_rad'] < 2e-5
            assert errors['previous_action'] < 1e-6
            cases.append({'key': key, 'n': len(obs), **errors})
    assert len(cases) == 33
    policy = D.parents[3] / 'assets/go2-rough/policy.pt'
    result = {
        'actor_sha256': hashlib.sha256(policy.read_bytes()).hexdigest(),
        'states': sum(x['n'] for x in cases),
        'max_errors': {n: max(row[n] for row in cases) for n in errors},
        'rows': cases,
    }
    (D / 'actor-audit.json').write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
