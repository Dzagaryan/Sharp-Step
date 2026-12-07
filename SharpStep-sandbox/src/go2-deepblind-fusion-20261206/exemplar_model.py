"""Sharp restoration by routing residuals from a fixed external training-patch gallery."""
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

TILE = 8
NTILES = 27 * 48
K = 16
SEED = 6261201
DCT_PAIRS = ((0,1),(1,0),(1,1),(0,2),(2,0),(1,2))
t = np.arange(TILE) + .5
DCT = np.array([np.outer(np.cos(np.pi*t*i/TILE),np.cos(np.pi*t*j/TILE)).ravel()/TILE
                for i,j in DCT_PAIRS],dtype='f4').T
LUMA = np.array([.2126,.7152,.0722],dtype='f4')


def tiles(image):
    if image.shape != (216,384,3):
        raise ValueError(image.shape)
    return image.reshape(27,TILE,48,TILE,3).transpose(0,2,1,3,4).reshape(NTILES,TILE*TILE,3)


def assemble(patches):
    return patches.reshape(27,48,TILE,TILE,3).transpose(0,2,1,3,4).reshape(216,384,3)


def visual(raw, anchor):
    # Contrast and phase are retained around each patch's mean intensity.
    channels = [v @ LUMA for v in (raw.astype('f4'),anchor.astype('f4'))]
    return np.column_stack([*(v @ DCT for v in channels), *(v.std(1) for v in channels),
                            raw.mean(1), anchor.mean(1)]).astype('f4')


def geometry(maps, ids):
    centers=np.array([ids%48*8+3.5,ids//48*8+3.5,np.ones(len(ids))],dtype='f4')
    coords = np.asarray(maps,dtype='f4') @ centers
    displacement=coords[:,:2] / coords[:,2:3] - centers[None,:2]
    return (displacement.transpose(2,0,1).reshape(len(ids),18)/8).clip(-8,8).astype('f4')


class Gallery:
    def __init__(self, path):
        with np.load(path) as f:
            self.data={k:f[k] for k in f.files}
        self.trees={}

    def lookup(self, visual_raw, excluded=None):
        d=self.data
        x=((visual_raw-d['v_mean'])/d['v_scale']).clip(-8,8)
        if excluded not in self.trees:
            ids=np.arange(len(d['vis'])) if excluded is None else np.flatnonzero(d['family']!=excluded)
            self.trees[excluded]=(ids,cKDTree(d['vis'][ids]))
        ids,tree=self.trees[excluded]
        _,local=tree.query(x,k=K,eps=.12,workers=1)
        return x,ids[local].astype('i4')

    def history(self, value, prefix):
        d=self.data
        x=value.reshape(-1,len(d[prefix+'_mean']))
        return (((x-d[prefix+'_mean']) @ d[prefix+'_basis'])/d[prefix+'_scale']).clip(-8,8).astype('f4')


class MemorySelector(nn.Module):
    def __init__(self):
        super().__init__()
        # Visual differences, and difference/product for path, sensor and command.
        self.score = nn.Sequential(nn.Linear(20+2*(18+12+12),64),nn.SiLU(),
                                   nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        self.keep = nn.Sequential(nn.Linear(20,24),nn.SiLU(),nn.Linear(24,1))
        with torch.no_grad():
            self.keep[-1].bias.fill_(2.5)

    def forward(self, query_visual, donor_visual, query_signals, donor_signals, enabled):
        pieces=[(query_visual[:,None]-donor_visual).abs()]
        for n,(query,donors) in enumerate(zip(query_signals,donor_signals,strict=True)):
            mask=enabled[:,n,None,None]
            pieces.extend([(query[:,None]-donors).abs()*mask,(query[:,None]*donors).clamp(-8,8)*mask])
        score=self.score(torch.cat(pieces,dim=-1)).squeeze(-1)
        return torch.cat([self.keep(query_visual),score],dim=1).softmax(1)


def restored(model, tensors, enabled):
    visual, donors, queries, signals, residuals, anchor = tensors
    weights=model(visual,donors,queries,signals,enabled)
    return (anchor + (weights[:,1:,None]*residuals).sum(1)).clamp(0,255)


def arrays(gallery, query, history, neighbors, indices=None):
    v,p,f,a=query
    if indices is not None:
        v,p,f,a,neighbors=(x[indices] for x in (v,p,f,a,neighbors))
    d=gallery.data
    s,c=history
    return (v,d['vis'][neighbors],(p,s[f],c[f]),(d['path'][neighbors],d['s'][neighbors],d['c'][neighbors]),
            d['residual'][neighbors],a.reshape(len(a),192))


def tensors(items,device):
    return tuple(tensors(x,device) if isinstance(x,tuple) else torch.as_tensor(x,device=device,dtype=torch.float32)
                 for x in items)
