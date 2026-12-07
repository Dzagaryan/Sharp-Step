"""Fit a signed achromatic correction by equal-family ridge regression and score five direct input sets."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from campaign_models import folder
from choice_cache import ANCHOR, ROOT as BANK, SEED
from choice_cohorts import mapping
from choice_train import Samples, avg
from convergence_validation import compare, PAIRS
from data import read
from detail_study import measure, MODES
from latent_study import baseline
from screen import atomic_torch, configure
from selection import digest
from sharp_choices import projected
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

ROOT = HERE / 'luminance-gain'
PENALTIES = (0., .0001, .001, .01, .1)
PIXELS = 768
VIS, MOT, SENSOR, CMD = 8, 10, 100, 42
DIM = VIS + MOT + 2*(SENSOR + CMD)


def history(x):
    return torch.cat((x.mean(1), x[:, -1] - x[:, 0]), dim=1).clamp(-8, 8)


def features(packet, anchor):
    img, origin, motion, sensors, cmds = packet
    diff = img - anchor
    amp = diff.square().mean(1, keepdim=True).sqrt()
    mean = anchor.mean(1, keepdim=True)
    lum = img.mean(1, keepdim=True)
    diff_mean = lum - mean
    def highpass(x, k):
        return x - F.avg_pool2d(F.pad(x, (k//2,)*4, mode='replicate'), k, stride=1)
    def norm(x):
        return (x*12).tanh()
    near = highpass(mean, 3)
    broad = highpass(mean, 9)
    visual = torch.cat((torch.ones_like(mean), mean-.5, norm(diff_mean), norm(near), norm(broad),
                        norm(highpass(lum, 3)), norm(highpass(lum, 9)), norm(amp)), dim=1)
    p = F.pad(mean, (1, 1, 1, 1), mode='replicate')
    dx = (p[:,:,1:-1,2:] - p[:,:,1:-1,:-2])*.5
    dy = (p[:,:,2:,1:-1] - p[:,:,:-2,1:-1])*.5
    xx = p[:,:,1:-1,2:] + p[:,:,1:-1,:-2] - 2*mean
    yy = p[:,:,2:,1:-1] + p[:,:,:-2,1:-1] - 2*mean
    xy = (p[:,:,2:,2:] + p[:,:,:-2,:-2] - p[:,:,:-2,2:] - p[:,:,2:,:-2])*.25
    h,w = mean.shape[-2:]
    rays = projected(motion, origin, h, w)
    rays = rays.reshape(len(img), 2, 9, 2, *rays.shape[-2:]) * 8
    coeff = []
    for field in rays.unbind(1):
        u,v = field.unbind(2)
        moments = torch.stack((u.mean(1), v.mean(1), u.square().mean(1), (u*v).mean(1), v.square().mean(1)), dim=1)
        full = F.interpolate(moments, size=(h,w), mode='bilinear', align_corners=False)
        coeff.append(norm(full*torch.cat((dx,dy,xx,xy,yy), dim=1)))
    local = torch.cat((visual, *coeff), dim=1)
    return amp, local, visual[:,[2,4]], torch.cat((history(sensors), history(cmds)), dim=1)


class LuminanceGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('coef', torch.zeros(DIM))

    def forward(self, packet, anchor):
        amp, local, basis, telemetry = features(packet, anchor)
        dot = F.conv2d(local, self.coef[:VIS+MOT].reshape(1,-1,1,1))
        gates = telemetry @ self.coef[VIS+MOT:].reshape(2, SENSOR+CMD).T
        alpha = (dot + (basis*gates[:,:,None,None]).sum(1, keepdim=True)).clamp(-1, 1)
        return (anchor + alpha*amp).clamp(0, 1)


def permitted(arm):
    path, cmd, sensors = ARMS[arm]
    return np.array([True]*VIS + [path]*MOT + ([sensors]*SENSOR + [cmd]*CMD)*2)


def solve_examples(data):
    sums = torch.zeros((DIM+1, DIM+1), device='cuda', dtype=torch.float64)
    draws = np.random.default_rng(SEED)
    for off in range(0,len(data.keys),3):
        ks = data.keys[off:off+3]
        packet, anchor, target = data.batch([(*k,0,0) for k in ks], 'full')
        amp, local, basis, telemetry = features(packet,anchor)
        indices = torch.as_tensor(np.stack([draws.choice(216*384,PIXELS,replace=False) for _ in ks]), device='cuda')
        def choose(x):
            return x.flatten(2).gather(2, indices[:,None].expand(-1,x.shape[1],-1)).transpose(1,2)
        mixed = (choose(basis)[:,:,:,None] * telemetry[:,None,None,:]).flatten(2)
        matrix = torch.cat((choose(local),mixed), dim=2) * choose(amp)
        targets = choose((target-anchor).mean(1,keepdim=True))
        block = torch.cat((matrix,targets),dim=2)
        # Each pixel has equal weight within a frame, and each family has equal total weight.
        fam = [len(data.by_family[r['family']]) for r in data.metadata(ks)]
        scale = torch.as_tensor(fam,device='cuda').rsqrt()[:,None,None]
        block = (block*scale).flatten(0,1)
        sums += (block.T @ block).double()
    return sums.cpu().numpy() / (len(data.families)*PIXELS)


def fit(gram, historical, arm):
    dest = ROOT/'fits'/f'luminance_gain-{arm}-{SEED}'
    if (dest/'done.json').is_file():
        return
    allowed = permitted(arm)
    square = gram[:-1,:-1][np.ix_(allowed, allowed)]
    cov = gram[:-1,-1][allowed]
    diag = np.maximum(square.diagonal(), 1.e-12)
    model = LuminanceGain().cuda()
    best = None
    curve = []
    for price in PENALTIES:
        coef = np.zeros(DIM,'f4')
        if price:
            coef[allowed] = np.linalg.solve(square + price*np.diag(diag), cov)
        model.coef.copy_(torch.from_numpy(coef))
        scores = measure(historical,baseline,model,arm,1)
        error = avg(scores)
        write_rows(dest/f'penalty-{price}.csv',scores)
        curve.append(dict(penalty=price,val_mse=error))
        if best is None or error < best[0]:
            best = (error,price)
            atomic_torch(dest/'best.pt', model.state_dict())
            write_rows(dest/'validation.csv', scores)
    base = read(folder(ANCHOR,'rgb',SEED)/'done.json')['parameters']
    save_json(dest/'done.json',dict(architecture='luminance_gain',arm=arm,seed=SEED,best=best[0],penalty=best[1],
              best_step=int(best[1]>0),parameters=base+DIM,trainable_parameters=DIM,history=curve))


@torch.inference_mode()
def run():
    configure()
    weights=folder(ANCHOR,'rgb',SEED)/'best.pt'
    files=(HERE/'luminance_gain.py',ROOT/'protocol.txt',HERE/'photometric-integral/direction-controls/gains.csv',weights,
           *(BANK/'cache'/s/'frames.csv' for s in ('train','historical','validation')))
    design={str(f.relative_to(HERE)):digest(f) for f in files}
    existing=ROOT/'registration.json'
    if existing.exists() and read(existing)!=design:
        raise ValueError('Luminance gain protocol changed')
    save_json(existing,design)
    stat=ROOT/'training-moments.npy'
    if not stat.is_file():
        gram=solve_examples(Samples('train'))
        if not np.isfinite(gram).all():
            raise ValueError('Training normal equations are not finite')
        temp=ROOT/'training-moments.partial.npy'
        np.save(temp,gram)
        temp.replace(stat)
    gram=np.load(stat)
    historical,dev=Samples('historical'),Samples('validation')
    results={}
    for arm in ARMS:
        fit(gram,historical,arm)
        dest=ROOT/'scores/luminance_gain'/(arm+'.csv')
        if not dest.is_file():
            model=LuminanceGain().cuda()
            model.load_state_dict(torch.load(ROOT/'fits'/f'luminance_gain-{arm}-{SEED}'/'best.pt',weights_only=True))
            measured=measure(dev,baseline,model,arm,1,MODES if arm=='full' else ('native',))
            write_rows(dest,measured)
        scores=rows(dest)
        for tag in {r['condition'] for r in scores}:
            results[arm if tag=='native' else tag]=mapping([r for r in scores if r['condition']==tag],'mse')
    pairs=[*PAIRS,('path','path_sensors'),*((m,'full') for m in MODES[1:])]
    write_rows(ROOT/'validation-gains.csv',[dict(before=b,after=a,**compare(results[b],results[a])) for b,a in pairs])
    from candidate_quality import audit
    from luminance_restore import LuminanceRestorer
    audit(dev,'luminance_gain',ROOT,LuminanceRestorer)
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    run()
