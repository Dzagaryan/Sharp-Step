"""Fit equal-capacity log-irradiance models and evaluate their whole-frame RGB effects."""
import argparse
import numpy as np
import torch
import torch.nn.functional as F

from campaign_models import folder
from choice_cache import ROOT as BANK, ANCHOR, SEED
from choice_cohorts import mapping
from choice_train import Samples, BATCH, SIDE, avg
from convergence_validation import compare, PAIRS
from data import read
from detail_study import measure, MODES
from latent_study import Targets, baseline, ROOT as SIDE_TARGETS
from photometric_integral import PhotometricIntegral, EPS, centered_log, relative_mean, pull_grid
from screen import atomic_torch, configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

ROOT = HERE / 'photometric-integral'
PROGRAMS = ('center_ratio', 'supervised_ratio')
STEPS = 1600
CHECKS = (400, 900, STEPS)


def register():
    files = (HERE / 'photometric_integral.py', HERE / 'photometric_study.py', ROOT / 'protocol.txt',
             BANK / 'anchor.json', SIDE_TARGETS / 'targets-registration.json', SIDE_TARGETS / 'targets.json')
    signature = {str(p.relative_to(HERE)): digest(p) for p in files}
    existing = ROOT / 'registration.json'
    if existing.exists() and read(existing) != signature:
        raise ValueError('Photometric model or training data changed')
    save_json(existing, signature)


def smoke():
    torch.manual_seed(SEED)
    increments = torch.randn(2, 4, 3, 5, 6) * .2
    log_ratio = centered_log(increments)
    torch.testing.assert_close(log_ratio.diff(dim=1), increments)
    torch.testing.assert_close(log_ratio[:, 2], torch.zeros_like(log_ratio[:, 2]))
    sharp = torch.rand(2, 3, 5, 6) * .7 + .05
    blur = (sharp + EPS) * relative_mean(log_ratio) - EPS
    recovered = (blur + EPS) / relative_mean(log_ratio) - EPS
    torch.testing.assert_close(recovered, sharp)
    torch.testing.assert_close(relative_mean(log_ratio), relative_mean(log_ratio.flip(1)))
    maps = torch.eye(3).repeat(2, 2, 9, 1, 1)
    image = torch.rand(2, 3, 20, 32); anchor = torch.rand_like(image)
    origin = torch.tensor([[0., 0.], [48., 24.]])
    path = maps[:, 0, ::2].clone()
    path[:, :, 0, 2] = 1
    grid = pull_grid(path, origin, 20, 32)
    moved = F.grid_sample(anchor, grid[:, 0], padding_mode='border', align_corners=False)
    torch.testing.assert_close(moved[:, :, :, 1:], anchor[:, :, :, :-1], atol=5e-6, rtol=0)
    maps[:, :, :, 0, 2] = torch.linspace(-1, 1, 9)
    sensors = torch.randn(2, 10, 50, requires_grad=True)
    commands = torch.randn(2, 10, 21, requires_grad=True)
    maps.requires_grad_()
    packet = image, origin, maps, sensors, commands
    model = PhotometricIntegral()
    torch.testing.assert_close(model(packet, anchor), anchor, rtol=0, atol=0)
    with torch.no_grad():
        model.estimate[-1].weight.normal_(std=.045)
        model.estimate[-1].bias[-1] = .2
    restored = model(packet, anchor)
    grads = torch.autograd.grad(restored.square().mean(), (maps, sensors, commands))
    norms = [g.norm().item() for g in grads]
    if min(norms) <= 0 or not np.isfinite(norms).all():
        raise ValueError('Missing gradient from direct signals to restored RGB')
    save_json(ROOT / 'smoke.json', dict(known_contrast_recovery=float((recovered-sharp).abs().max()),
              time_reversal_integral=True, exact_anchor=True, map_direction=True, gradient_path_sensor_command=norms))


def fit(train, validation, targets, program, arm):
    dest = ROOT / 'fits' / f'{program}-{arm}-{SEED}'
    if (dest / 'done.json').is_file():
        return
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    model = PhotometricIntegral().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=1e-5)
    rng = np.random.default_rng(SEED); drop = np.random.default_rng(SEED + 40)
    resume = dest / 'resume.pt'
    if resume.is_file():
        state = torch.load(resume, weights_only=False, map_location='cuda')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optim']); schedule.load_state_dict(state['schedule'])
        rng.bit_generator.state = state['rng']; drop.bit_generator.state = state['drop']
        start, best, history = state['step'], state['best'], state['history']
    else:
        start = 0
        model.eval()
        initial = measure(validation, baseline, model, arm, 1)
        best = (avg(initial), 0)
        np.testing.assert_allclose(best[0], avg(rows(BANK / 'cache/historical/frames.csv')), rtol=0, atol=1e-8)
        history = [dict(step=0, val_mse=best[0])]
        atomic_torch(dest / 'best.pt', model.state_dict())
        write_rows(dest / 'validation.csv', initial)
    for step in range(start + 1, STEPS + 1):
        picks = train.sample(rng)
        packet, anchor, ref = train.batch(picks, arm, SIDE, dropout=drop.random((BATCH, 3)) >= .05)
        model.train()
        center, log_ratio = model.restore(packet, anchor)
        objective = (center - ref).square().mean()
        if program == 'supervised_ratio':
            paired = targets.batch(picks, SIDE)
            truth = (paired + EPS).log() - (ref[:, None] + EPS).log()
            objective = objective + .02 * F.smooth_l1_loss(log_ratio[:, (0, 4)], truth, beta=.06)
        loss = objective * 100
        if not loss.isfinite():
            raise ValueError((program, arm, step, 'nonfinite loss'))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step(); schedule.step()
        if step in CHECKS:
            model.eval()
            result = measure(validation, baseline, model, arm, 1)
            metric = avg(result)
            history.append(dict(step=step, val_mse=metric))
            if metric < best[0]:
                best = (metric, step)
                atomic_torch(dest / 'best.pt', model.state_dict())
                write_rows(dest / 'validation.csv', result)
            print(program, arm, step, round(metric, 5), flush=True)
        if step % 200 == 0:
            atomic_torch(resume, dict(step=step, model=model.state_dict(), optim=opt.state_dict(),
                         schedule=schedule.state_dict(), rng=rng.bit_generator.state, drop=drop.bit_generator.state,
                         history=history, best=best))
    backbone = read(folder(ANCHOR, 'rgb', SEED) / 'done.json')['parameters']
    trainable = sum(p.numel() for p in model.parameters())
    save_json(dest / 'done.json', dict(architecture=program, arm=arm, seed=SEED, steps=STEPS, parameters=backbone+trainable,
              trainable_parameters=trainable, best_step=best[1], best=best[0], history=history))
    resume.unlink(missing_ok=True)


def evaluate(data, program, arm):
    dest = ROOT / 'scores' / program / (arm + '.csv')
    if dest.exists():
        return
    model = PhotometricIntegral().cuda().eval()
    model.load_state_dict(torch.load(ROOT / 'fits' / f'{program}-{arm}-{SEED}' / 'best.pt', weights_only=True, map_location='cuda'))
    write_rows(dest, measure(data, baseline, model, arm, 1, MODES if arm == 'full' else ('native',)))


def summarize():
    table = []
    effects = {}
    for program in PROGRAMS:
        systems = {}
        for arm in ARMS:
            file = ROOT / 'scores' / program / (arm + '.csv')
            if not file.exists():
                continue
            records = rows(file)
            systems[arm] = mapping([r for r in records if r['condition'] == 'native'], 'mse')
            if len(systems[arm]) != 1155:
                raise ValueError('Incomplete development frames')
            if arm == 'full':
                for mode in MODES[1:]:
                    values = mapping([r for r in records if r['condition'] == mode], 'mse')
                    table.append(dict(program=program, before=mode, after=arm, **compare(values, systems[arm])))
        for a,b in PAIRS:
            if a in systems and b in systems:
                table.append(dict(program=program, before=a, after=b, **compare(systems[a], systems[b])))
        if 'full' in systems and 'rgb' in systems:
            effects[program] = (systems['rgb'], systems['full'])
    if table:
        write_rows(ROOT / 'validation-gains.csv', table)
    if len(effects) == 2:
        reference = effects[PROGRAMS[0]][0]
        if any(m.keys() != reference.keys() for pair in effects.values() for m in pair):
            raise ValueError('Different frames for objective comparisons')
        families = sorted({k[0] for k in reference})
        values = np.array([[[np.mean([m[k] for k in reference if k[0] == f]) for m in effects[p]]
                            for p in PROGRAMS] for f in families])
        def interaction(means):
            gains = 100 * (1 - means[..., 1] / means[..., 0])
            return gains[..., 1] - gains[..., 0]
        draws = np.random.default_rng(126206).integers(len(families), size=(20000, len(families)))
        low, high = np.quantile(interaction(values[draws].mean(1)), (.025, .975))
        save_json(ROOT / 'objective-interaction.json', dict(frames=len(reference), families=len(families),
                  difference_pp=interaction(values.mean(0)), low=low, high=high))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('run', 'smoke', 'quality'))
    args = parser.parse_args()
    configure()
    if args.action == 'smoke':
        smoke()
        return
    if args.action == 'quality':
        from candidate_quality import audit
        from photometric_restore import PhotometricRestorer
        from time import sleep
        data = Samples('validation')
        for program in PROGRAMS:
            while not all((ROOT / 'scores' / program / (arm+'.csv')).is_file() for arm in ARMS):
                sleep(15)
            audit(data, program, ROOT, PhotometricRestorer)
    else:
        register(); smoke()
        train, historical, validation = (Samples(s) for s in ('train', 'historical', 'validation'))
        targets = Targets(train)
        for program in PROGRAMS:
            for arm in ARMS:
                fit(train, historical, targets, program, arm)
            for arm in ARMS:
                evaluate(validation, program, arm)
            summarize()
    from followup_jobs import publish
    publish()


if __name__ == '__main__':
    main()
