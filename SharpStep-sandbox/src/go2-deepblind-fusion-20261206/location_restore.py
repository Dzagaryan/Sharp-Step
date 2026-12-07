"""Apply the trained hard selector to a whole RGB exposure and delivered robot packets."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image

from campaign_models import decode, folder, predict, source
from data import read
from fusion import Fusion
from location_gate import CONDITIONS, LEVELS, activities, restore
from location_study import RECIPES, ROOT
from optical_fusion import OpticalFusion
from pilot_restore import PilotRestorer
from screen import SEEDS, configure
from selection import digest
from study_data import IDENTITY, PREVIOUS, save_json


class LocalRestorer(PilotRestorer):
    def __init__(self, recipe, device):
        configure()
        cv2.setNumThreads(1)
        self.name = self.recipe = recipe
        self.device = device
        self.use_p = self.use_c = self.use_s = True
        weights = folder(recipe, 'full', SEEDS[0]) / 'best.pt'
        self.weight_hash = digest(weights)
        if self.weight_hash != read(ROOT / 'registration.json')['weights'][recipe]:
            raise ValueError(f'Checkpoint differs from registered study: {weights}')
        self.policy = read(ROOT / recipe / 'selectors.json')
        self.policy_hash = digest(ROOT / recipe / 'selectors.json')
        _, architecture = decode(recipe)
        self.net = OpticalFusion(architecture) if source(recipe) else Fusion(architecture)
        self.net.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'))
        self.net.to(device).eval()
        norm = PREVIOUS.parent / 'go2-deblur-multimodal-20261204' / 'normalization.npz'
        with np.load(norm) as f:
            self.sm, self.sd, self.cm, self.cd = (f[k].reshape(1, 10, -1) for k in ('sm','sd','cm','cd'))

    @torch.inference_mode()
    def image(self, packet):
        x, xy, path, sensors, commands = packet
        maps = path if source(self.recipe) else path[:, 0]
        pred = predict(self.recipe, self.net, (x, xy, maps, sensors, commands))
        return pred[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()

    @torch.inference_mode()
    def gated(self, rgb, packet, condition, level='full'):
        x, xy, path, sensors, commands = packet
        state = float(activities(path, sensors, commands)[condition].item())
        active = self.image(packet)
        if condition == 'no_commands':
            commands = torch.zeros_like(commands)
        elif condition == 'no_sensors':
            sensors = torch.zeros_like(sensors)
        elif condition == 'no_path':
            path = torch.as_tensor(IDENTITY, device=x.device).expand_as(path)
        else:
            raise ValueError(condition)
        disabled = self.image((x, xy, path, sensors, commands))
        return restore(rgb, disabled, active, condition, state, self.policy[condition], level)

    def __call__(self, rgb, recording, center, condition, level='full'):
        return self.gated(rgb, self.prepare(rgb, recording, center), condition, level)


def verify(recipe, device):
    from development_inputs import DevelopmentInputs
    from shutter_visibility import rows

    model = LocalRestorer(recipe, device)
    data = DevelopmentInputs('development_validation')
    grouped = {}
    for i, j in data.new_hard:
        grouped.setdefault(i, []).append(j)
    recorded = {(r['route'], int(r['frame']), r['condition']): float(r['full'])
                for r in rows(ROOT / recipe / 'validation-frames.csv')}
    # First and last strong exposures across all routes, and both cold-start regimes.
    tests = [(i, ids[0] if k % 2 == 0 else ids[-1]) for k, (i, ids) in enumerate(grouped.items())]
    first = next(iter(grouped))
    tests = sorted(set(tests + [(first, 0), (first, 7)]))
    results = []
    for i, j in tests:
        route = data.routes[i]
        motion = Path(route.r['motion'])
        rec = model.open(motion, motion.parents[1] / 'wire.json')
        rgb = route.x[j]
        packet = model.prepare(rgb, rec, (j + .5) / 30)
        offline, _ = data.batch([(i,j,0,0)], 'full', device=device)
        for a,b in zip(packet, offline, strict=True):
            torch.testing.assert_close(a,b,rtol=0,atol=2e-5)
        for condition in CONDITIONS:
            output = model.gated(rgb, packet, condition)
            reference = model.gated(rgb, offline, condition)
            # A tiny difference in the two trajectory preparations can round across an RGB8 boundary.
            difference = np.abs(output.astype('i2') - reference)
            maximum = int(difference.max())
            if maximum > 1:
                raise ValueError((recipe, route.r['key'], j, condition, maximum))
            mse = float(np.square(output.astype('f8') - route.y[j]).mean())
            archived = recorded.get((route.r['key'], route.r['ids'][j], condition))
            results.append(dict(route=route.r['key'], frame=route.r['ids'][j], condition=condition,
                                mse=mse, archived_batched_gpu_mse=archived, max_channel_difference=maximum,
                                different_rgb_channels=int(np.count_nonzero(difference))))
    # Native versus gated end-to-end including robot feature preparation, transfer and RGB8 return.
    # Force completed RGB results on both paths. Benchmark on the same exposure and alternate order.
    native = lambda: model.image(model.prepare(rgb, rec, (j + .5) / 30))
    gated = lambda: model(rgb, rec, (j + .5) / 30, 'no_commands')
    durations = {'native': [], 'gated': []}
    procedures = [('native', native), ('gated', gated)]
    for t in range(13):
        for name, run in (procedures if t % 2 == 0 else procedures[::-1]):
            start = perf_counter(); run(); ms = (perf_counter()-start)*1000
            if t >= 3:
                durations[name].append(ms)
    profile = {k:dict(median_ms=median(v), p95_ms=float(np.percentile(v,95)), trials=len(v)) for k,v in durations.items()}
    quick = [abs(r['mse']-r['archived_batched_gpu_mse']) for r in results if r['archived_batched_gpu_mse'] is not None]
    if not quick or len(grouped) != 12:
        raise ValueError('Missing development comparisons')
    save_json(ROOT / recipe / ('packet-replay-'+device+'.json'), dict(recipe=recipe, tests=results,
        weights=model.weight_hash, policy=model.policy_hash, parameters=sum(p.numel() for p in model.net.parameters()),
        max_abs_mse_difference_from_batched_gpu=max(quick), active_rules=len(model.policy['no_commands']['full']),
        device=device, torch_threads=torch.get_num_threads(), includes_recording_open=False,
        includes_packet_preparation=True, shared_workstation=True, timings=profile))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe', choices=RECIPES, required=True)
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    p.add_argument('--verify', action='store_true')
    p.add_argument('--condition', choices=CONDITIONS, default='no_commands')
    p.add_argument('--level', choices=LEVELS, default='full')
    for name in ('image','motion','wire','out'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--center-s', type=float)
    a = p.parse_args()
    if a.verify:
        verify(a.recipe, a.device)
    else:
        if any(v is None for v in (a.image,a.motion,a.wire,a.center_s,a.out)):
            p.error('Provide --image, --motion, --wire, --center-s and --out for restoration')
        m = LocalRestorer(a.recipe,a.device)
        rgb = np.asarray(Image.open(a.image).convert('RGB'))
        Image.fromarray(m(rgb,m.open(a.motion,a.wire),a.center_s,a.condition,a.level)).save(a.out)
