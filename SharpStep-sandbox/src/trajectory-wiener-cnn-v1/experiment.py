"""Train and test a patchwise physical inverse with a learned residual RGB correction."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.stats import t
from skimage.metrics import structural_similarity
from torch import nn

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
sys.path.insert(0, str(RUNS.parent / 'control_gs'))
from restoration_gs import CORPUS, RUN, load_network, load_poses, restore_frame, rays

SIZE, CORE, MARGIN = 48, 32, 8
SEED, STEPS, BATCH = 4912, 750, 16
MODES = ('blind', 'uniform', 'rapid')
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
cv_threads = __import__('cv2').setNumThreads(1)

def save(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def paths(pose, xy):
    """Nine midpoint samples, projected at tile center on a 1.5 m plane."""
    times = (np.arange(9) + .5) * 4 / 9
    lo = times.astype(int)
    a = times - lo
    node = pose[lo] * (1-a[:, None]) + pose[lo+1] * a[:, None]
    rot = Rotation.from_rotvec(node[:, 3:]).as_matrix()
    point = np.column_stack([np.ones(len(xy)), (191.5-xy[:,0])/276, (107.5-xy[:,1])/276]) * 1.5
    v = np.einsum('nki,kij->nkj', point[:,None] - node[None,:,:3], rot)
    uv = np.array([191.5,107.5]) - 276*v[:,:,1:]/v[:,:,:1]
    return (uv-xy[:,None]).astype('f4')

def extent(pose):
    d = paths(pose, np.array([[191.5,107.5]]))[0]
    return float(np.linalg.norm(d.max(0)-d.min(0)))

class Restorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(8,24,3,padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(24,24,3,padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(24,24,3,padding=2,dilation=2), nn.LeakyReLU(.1),
            nn.Conv2d(24,3,3,padding=1))
        nn.init.zeros_(self.layers[-1].bias)
        nn.init.normal_(self.layers[-1].weight, std=.001)

    def forward(self, rgb, offsets, noise):
        # Bilinear splatting preserves fractional-pixel motion in the local PSF.
        n, _, h, w = rgb.shape
        low = offsets.floor().long()
        part = offsets - low
        kernel = rgb.new_zeros(n,h*w)
        for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
            x = (low[:,:,0]+dx) % w
            y = (low[:,:,1]+dy) % h
            weight = (part[:,:,0] if dx else 1-part[:,:,0]) * (part[:,:,1] if dy else 1-part[:,:,1])
            kernel.scatter_add_(1,y*w+x,weight/offsets.shape[1])
        otf = torch.fft.rfft2(kernel.view(n,h,w))
        reg = .04 + 15*noise.square()
        gain = otf.conj()*(1+reg)/(otf.abs().square()+reg)
        inverse = torch.fft.irfft2(torch.fft.rfft2(rgb)*gain[:,None],s=(h,w))
        delta = (inverse-rgb).clamp(-.6,.6)
        scale = offsets.square().sum(-1).mean(1).sqrt().view(n,1,1,1)/5
        inp = torch.cat([rgb-.5,delta,scale.expand(n,1,h,w),noise[:,None].expand(n,1,h,w)*20],1)
        return rgb + .5*delta + self.layers(inp)

def inputs(x):
    return torch.from_numpy(x).permute(0,3,1,2).float()/255

def prepare():
    rng = np.random.default_rng(SEED)
    design = json.loads((CORPUS/'design.json').read_text())['clips']
    ids = [s['clip_id'] for s in design if s['split']=='train']
    truth = {c:load_poses(c,True)[0]['oracle'] for c in ids}
    magnitude = {c:np.array([extent(p) for p in poses]) for c,poses in truth.items()}
    threshold = float(np.quantile(np.concatenate(list(magnitude.values())),.75))
    image, target, guidance, rapid = [], [], [], []
    for c in ids:
        with np.load(CORPUS/'frames'/f'{c}.npz') as z:
            raw, ref = z['blur_20ms'], z['target']
        for f in range(len(raw)):
            xy = np.column_stack([rng.integers(0,raw.shape[2]-SIZE+1,4),rng.integers(0,raw.shape[1]-SIZE+1,4)])
            guidance.extend(paths(truth[c][f],xy+(SIZE-1)/2))
            for x,y in xy:
                image.append(raw[f,y:y+SIZE,x:x+SIZE].copy())
                target.append(ref[f,y:y+SIZE,x:x+SIZE].copy())
                rapid.append(magnitude[c][f]>=threshold)
    return np.stack(image),np.stack(target),np.stack(guidance),np.array(rapid),threshold

def train(modes=MODES):
    image, target, guide, rapid, threshold = prepare()
    logs={}
    for mode in modes:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        net = Restorer()
        opt = torch.optim.Adam(net.parameters(),lr=.0018)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00015)
        losses=[]
        for i in range(STEPS):
            ix = rng.integers(0,len(image),BATCH)
            hard = rng.choice(np.flatnonzero(rapid),BATCH//2)
            if mode in ('rapid','rapid_blind'):
                ix[:len(hard)] = hard
            x,y = inputs(image[ix]), inputs(target[ix])
            path = torch.from_numpy(guide[ix])
            if mode in ('blind','rapid_blind'):
                path = torch.zeros_like(path)
            # Photon shot/read noise augmentation on a third of training patches.
            use_noise = torch.rand(BATCH,1,1,1)<1/3
            budget = 1000+2000*torch.rand(BATCH,1,1,1)
            noisy = (torch.poisson(x*budget) + 3*torch.randn_like(x))/budget
            x = torch.where(use_noise,(noisy*255).round().clamp(0,255)/255,x)
            noise = (use_noise/budget.sqrt()).view(BATCH,1,1)
            pred = net(x,path,noise)
            diff = (pred-y)[:,:,MARGIN:-MARGIN,MARGIN:-MARGIN]
            loss = diff.square().mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            losses.append(float(loss.detach()))
        torch.save(net.state_dict(),HERE/f'{mode}.pt')
        logs[mode] = [float(np.mean(losses[:50])),float(np.mean(losses[-50:]))]
        print(mode,logs[mode],flush=True)
    save('training.json' if modes==MODES else 'training-extra.json',dict(steps=STEPS,patches=len(image),threshold=threshold,loss_first_last=logs,parameters=sum(p.numel() for p in net.parameters())))

@torch.inference_mode()
def restore(net, image, pose, noise=0.):
    h,w = image.shape[:2]
    pad = np.pad(image,((MARGIN,MARGIN+(-h)%CORE),(MARGIN,MARGIN+(-w)%CORE),(0,0)),mode='reflect')
    pts = np.array([(x,y) for y in range(0,h,CORE) for x in range(0,w,CORE)])
    tiles = inputs(np.stack([pad[y:y+SIZE,x:x+SIZE] for x,y in pts]))
    field = torch.from_numpy(paths(pose,pts+(CORE-1)/2))
    estimate = net(tiles,field,torch.full((len(tiles),1,1),float(noise)))[:,:,MARGIN:-MARGIN,MARGIN:-MARGIN]
    array = estimate.mul(255).round().clamp(0,255).byte().permute(0,2,3,1).numpy()
    canvas = np.empty((h+(-h)%CORE,w+(-w)%CORE,3),'u1')
    for (x,y),patch in zip(pts,array):
        canvas[y:y+CORE,x:x+CORE]=patch
    return canvas[:h,:w]

def metrics(im,target):
    d = im.astype('f8')-target
    return [float(10*np.log10(255**2/np.mean(d*d))),float(structural_similarity(target,im,channel_axis=2,data_range=255))]

def models():
    nets={}
    for mode in MODES:
        net = Restorer()
        net.load_state_dict(torch.load(HERE/f'{mode}.pt',weights_only=True))
        nets[mode]=net.eval()
    return nets

def evaluate():
    nets = models()
    threshold = json.loads((HERE/'training.json').read_text())['threshold']
    old = load_network(RUN/'shared.pt')
    data=[]
    for j in range(51,61):
        c=f'{j:02}'
        poses=load_poses(c,True)[0]
        with np.load(CORPUS/'frames'/f'{c}.npz') as z:
            raw,ref=z['blur_20ms'],z['target']
        for f in range(5,150,10):
            img,y,p=raw[f],ref[f],poses['oracle'][f]
            output={'raw':img,'previous_truth':restore_frame(raw,f,p,rays(),old)}
            for name,path in [('blind',0*p),('uniform',p),('rapid',p),('zero',0*p),('wrong',poses['oracle'][(f+75)%150]),('sensor',poses['S_joint'][f]),('command_sensor',poses['C_joint'][f])]:
                output[name]=restore(nets.get(name,nets['rapid']),img,path)
            data.append(dict(route=c,frame=f,rapid=extent(p)>=threshold,metrics={k:metrics(v,y) for k,v in output.items()}))
        print('score',c,flush=True)
    save('test-frames.json',data)

if __name__=='__main__':
    if sys.argv[1]=='train':train()
    elif sys.argv[1]=='matched':train(('rapid_blind',))
    else:evaluate()
