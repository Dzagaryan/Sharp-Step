"""Measure how much RGB error could be removed by changing only confidence in a working photometric candidate."""
import numpy as np
import torch

from choice_train import Samples
from choice_cohorts import mapping
from convergence_validation import compare
from data import read
from photometric_study import ROOT, PROGRAMS, SEED
from photometric_integral import EPS, PhotometricIntegral, relative_mean
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows

DEST=ROOT/'gate-diagnostic'


def coefficients(direction,residual,axes):
    num=(direction*residual).sum(axes,keepdim=True)
    den=direction.square().sum(axes,keepdim=True)
    return (num/den.clamp_min(1.e-12)).clamp(-1,1)


@torch.inference_mode()
def measure(data,program):
    weights=ROOT/'fits'/f'{program}-full-{SEED}'/'best.pt'
    source=ROOT/'scores'/program/'full.csv'
    dest=DEST/(program+'.csv')
    if dest.exists():
        return rows(dest)
    model=PhotometricIntegral().cuda().eval()
    model.load_state_dict(torch.load(weights,map_location='cuda',weights_only=True))
    saved=mapping([r for r in rows(source) if r['condition']=='native'],'mse')
    record=[]
    for off in range(0,len(data.keys),3):
        ks=data.keys[off:off+3]
        packet,anchor,target=data.batch([(*k,0,0) for k in ks],'full')
        restored,log=model.restore(packet,anchor)
        candidate=(packet[0]+EPS)/relative_mean(log)-EPS
        diff=candidate-anchor
        residual=target-anchor
        pixel=coefficients(diff,residual,(1,))
        frame=coefficients(diff,residual,(1,2,3))
        b,c,h,w=anchor.shape
        def blocks(val):
            return val.reshape(b,c,h//8,8,w//8,8)
        tile=coefficients(blocks(diff),blocks(residual),(1,3,5))
        borrowed=(blocks(anchor)+tile*blocks(diff)).reshape_as(anchor)
        images={'anchor':anchor,'candidate':candidate,'native':restored,'known_frame':anchor+frame*diff,
                'known_tile':borrowed,'known_pixel_unsigned':anchor+pixel.clamp_min(0)*diff,'known_pixel_signed':anchor+pixel*diff}
        block=data.metadata(ks)
        for tag,out in images.items():
            error=(out.clamp(0,1).mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3)).tolist()
            for meta,m in zip(block,error,strict=True):
                meta[tag]=m
                if tag=='native':
                    np.testing.assert_allclose(m,saved[meta['family'],meta['route'],str(meta['frame'])],atol=1.e-8,rtol=0)
        record.extend(block)
    write_rows(dest,record)
    return record


def main():
    configure()
    weights=[ROOT/'fits'/f'{p}-full-{SEED}'/'best.pt' for p in PROGRAMS]
    files=[*weights,HERE/'photometric_gate_bound.py',ROOT/'privileged-radiometry/gains.csv',DEST/'protocol.txt']
    lock={str(p.relative_to(HERE)):digest(p) for p in files}
    existing=DEST/'registration.json'
    if existing.exists() and read(existing)!=lock:
        raise ValueError('Gate experiment changed')
    save_json(existing,lock)
    data=Samples('validation')
    output=[]
    for p in PROGRAMS:
        measured=measure(data,p)
        for b,a in [('anchor','candidate'),('native','known_frame'),('native','known_tile'),('native','known_pixel_unsigned'),
                    ('native','known_pixel_signed'),('known_pixel_unsigned','known_pixel_signed')]:
            output.append(dict(program=p,before=b,after=a,**compare(mapping(measured,b),mapping(measured,a))))
    write_rows(DEST/'gains.csv',output)


if __name__=='__main__':
    main()
