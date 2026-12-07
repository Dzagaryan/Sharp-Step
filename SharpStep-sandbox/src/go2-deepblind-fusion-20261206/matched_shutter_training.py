"""Train comparable RGB and multimodal heads on the same strong frames and random windows."""
import numpy as np
import torch

from campaign_models import folder
from choice_cache import ROOT as BANK, SEED, ANCHOR
from choice_train import avg, BATCH, SIDE
from data import read
from detail_study import measure
from frame_adaptation_study import CHECKS
from latent_study import baseline
from screen import atomic_torch
from shutter_visibility import rows
from study_data import save_json, write_rows


def fit(train, val, mode, arm, root, factory):
    dest = root/'fits'/f'{mode}-{arm}-{SEED}'
    if (dest/'done.json').exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    net = factory(mode).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CHECKS[-1], eta_min=1.e-5)
    draws = np.random.default_rng(SEED)
    masks = np.random.default_rng(SEED+40)
    resume = dest/'resume.pt'
    if resume.is_file():
        s = torch.load(resume, weights_only=False, map_location='cuda')
        net.load_state_dict(s['net'])
        opt.load_state_dict(s['opt'])
        sched.load_state_dict(s['sched'])
        draws.bit_generator.state, masks.bit_generator.state = s['draws'], s['masks']
        start, best, curve = s['step'], s['best'], s['curve']
    else:
        start = 0
        rec = measure(val, baseline, net.eval(), arm, 1)
        best = (avg(rec), 0)
        np.testing.assert_allclose(best[0], avg(rows(BANK/'cache/historical/frames.csv')), atol=1.e-8, rtol=0)
        curve = [dict(step=0, val_mse=best[0])]
        atomic_torch(dest/'best.pt', net.state_dict())
        write_rows(dest/'validation.csv', rec)
    for step in range(start+1, CHECKS[-1]+1):
        packet, anchor, target = train.batch(train.sample(draws), arm, SIDE, dropout=masks.random((BATCH, 3))>=.05)
        pred = net.train()(packet, anchor)
        opt.zero_grad(set_to_none=True)
        (100*(target-pred).square().mean()).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in CHECKS:
            rec = measure(val, baseline, net.eval(), arm, 1)
            mse = avg(rec)
            curve.append(dict(step=step, val_mse=mse))
            write_rows(dest/f'step-{step}.csv', rec)
            if mse < best[0]:
                best = (mse, step)
                atomic_torch(dest/'best.pt', net.state_dict())
                write_rows(dest/'validation.csv', rec)
            print(mode, arm, step, mse, flush=True)
        if step % 200 == 0:
            atomic_torch(resume, dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                step=step, best=best, curve=curve, draws=draws.bit_generator.state, masks=masks.bit_generator.state))
    base = read(folder(ANCHOR,'rgb',SEED)/'done.json')['parameters']
    count = sum(p.numel() for p in net.parameters())
    save_json(dest/'done.json', dict(architecture=mode, arm=arm, seed=SEED, steps=CHECKS[-1], best=best[0],
              best_step=best[1], parameters=base+count, trainable_parameters=count, history=curve))
    resume.unlink(missing_ok=True)
