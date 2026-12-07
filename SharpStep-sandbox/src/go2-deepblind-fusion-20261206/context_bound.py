"""Bound any convex tile-wise mixture of two frozen RGB8 estimates, including output rounding."""
import numpy as np
import torch
import torch.nn.functional as F

from context_cache import ROOT
from context_study import PairedSamples,RECIPE
from convergence_validation import compare
from choice_cohorts import mapping
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import ARMS,HERE,save_json,write_rows
from data import read


def bound(pair,target,tile):
    a,b=pair.double().mul(255).round().chunk(2,dim=1)
    y=target.double().mul(255).round()
    delta=b-a
    pool=lambda x:F.avg_pool2d(x.mean(1,keepdim=True),tile,tile)
    spread=lambda x:x.repeat_interleave(tile,2).repeat_interleave(tile,3)
    box=pool((y-y.clamp(torch.minimum(a,b),torch.maximum(a,b))).square())
    def value_and_slope(alpha):
        diff=a+spread(alpha)*delta-y
        residual=diff.sign()*(diff.abs()-.5001).clamp_min(0)
        return pool(residual.square()),2*pool(residual*delta)
    low,high=torch.zeros_like(box),torch.ones_like(box)
    for _ in range(18):
        mid=(low+high)*.5
        _,derivative=value_and_slope(mid)
        low=torch.where(derivative<0,mid,low)
        high=torch.where(derivative<0,high,mid)
    mid=(low+high)*.5
    relaxed,slope=value_and_slope(mid)
    tangent=relaxed+torch.minimum(-mid*slope,(1-mid)*slope)
    lower=torch.maximum(box,tangent-1.e-9)
    optimal=(pool((y-a)*delta)/pool(delta.square()).clamp_min(1.e-16)).clamp(0,1)
    attained=pool(((a+spread(optimal)*delta).round()-y).square())
    if torch.any(lower>attained+1.e-8):
        raise ValueError('Lower bound exceeds an attainable restoration')
    return {'tiled':pool((a-y).square()),'reference_choice':attained,'box_floor':box,'tile_floor':lower}


def check():
    torch.manual_seed(126206)
    # Enumerate both ties and open intervals in exact arithmetic on small integer examples.
    rgb=torch.randint(0,12,(16,6,2,2)).float()/255
    target=torch.randint(0,12,(16,3,2,2)).float()/255
    res=bound(rgb,target,2)
    from fractions import Fraction
    changes=sorted({Fraction(0),Fraction(1)}|{Fraction(2*j+1,2*k) for k in range(1,12) for j in range(k)})
    choices=sorted(set(changes+[(a+b)/2 for a,b in zip(changes,changes[1:])]))
    x=(rgb*255).round().int().numpy()
    truth=(target*255).round().int().numpy()
    for i,arr in enumerate(x):
        a,b=np.split(arr,2)
        def loss(v):
            num=a*v.denominator+(b-a)*v.numerator
            below,rem=np.divmod(num,v.denominator)
            up=(2*rem>v.denominator)|((2*rem==v.denominator)&(below%2==1))
            return np.mean((below+up-truth[i])**2)
        exact=min(loss(v) for v in choices)
        if not (res['tile_floor'][i].item()<=exact+1.e-8<=res['reference_choice'][i].item()+2.e-8):
            raise ValueError('Synthetic exact optimum escaped the interval')


@torch.inference_mode()
def run():
    configure()
    check()
    dest=ROOT/'bounds'
    files=(HERE/'context_bound.py',ROOT/'bound-protocol.txt',ROOT/'cache-design.json')
    design={str(f.relative_to(HERE)):digest(f) for f in files}
    if (dest/'design.json').exists() and read(dest/'design.json')!=design:
        raise ValueError('Changed bound protocol')
    save_json(dest/'design.json',design)
    for split in ('historical','validation'):
        source=dest/split/'frames.csv'
        if not source.exists():
            data=PairedSamples(split)
            rec=[]
            for off in range(0,len(data.keys),3):
                keys=data.keys[off:off+3]
                _,pair,target=data.batch([(*k,0,0) for k in keys],'rgb')
                vals=bound(pair,target,8)
                columns={k:v.mean((1,2,3)).tolist() for k,v in vals.items()}
                rec.extend(dict(**meta,**{k:v[j] for k,v in columns.items()}) for j,meta in enumerate(data.metadata(keys)))
            write_rows(source,rec)
        scores=rows(source)
        ref=mapping(scores,'tiled')
        write_rows(dest/split/'gains.csv',[dict(before='tiled',after=tag,**compare(ref,mapping(scores,tag)))
                       for tag in ('reference_choice','box_floor','tile_floor')])
        if split=='validation':
            floor=mapping(scores,'tile_floor')
            checks=[]
            for arm in ARMS:
                path=ROOT/'scores'/RECIPE/(arm+'.csv')
                if path.is_file():
                    native=mapping([r for r in rows(path) if r['condition']=='native'],'mse')
                    if native.keys()!=floor.keys():
                        raise ValueError('Mismatched validation population')
                    gap=min(native[k]-floor[k] for k in floor)
                    if gap< -1.e-8:
                        raise ValueError('A working model exceeded the bound')
                    checks.append(dict(arm=arm,frames=len(native),smallest_gap_mse=gap))
            if checks:
                write_rows(dest/split/'verified-models.csv',checks)
        print(split,len(ref),flush=True)


if __name__=='__main__':
    run()
