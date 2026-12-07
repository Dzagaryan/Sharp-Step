"""Measure validation errors in learned endpoint radiometry separately from restoration of the central RGB."""
import numpy as np
import torch

from choice_cohorts import mapping
from choice_train import Samples
from convergence_validation import compare
from latent_study import Targets
from photometric_study import ROOT, PROGRAMS, PhotometricIntegral, EPS, SEED
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import ARMS, HERE, save_json, write_rows

DEST = ROOT/'radiometry'


@torch.inference_mode()
def measure(data, targets, arm):
    path = DEST/(arm+'.csv')
    if path.exists():
        return rows(path)
    models = {}
    saved = {}
    for program in PROGRAMS:
        m = PhotometricIntegral().cuda().eval()
        m.load_state_dict(torch.load(ROOT/'fits'/f'{program}-{arm}-{SEED}'/'best.pt', map_location='cuda', weights_only=True))
        models[program]=m
        saved[program]={(r['route'],int(r['frame'])):float(r['mse']) for r in rows(ROOT/'scores'/program/(arm+'.csv')) if r['condition']=='native'}
    output=[]
    for offset in range(0,len(data.keys),3):
        ks=data.keys[offset:offset+3]
        picks=[(*k,0,0) for k in ks]
        packet,anchor,target=data.batch(picks,arm)
        sides=targets.batch(picks)
        truth=(sides+EPS).log()-(target[:,None]+EPS).log()
        block=data.metadata(ks)
        floor=truth.double().square().mean((1,2,3,4)).tolist()
        for meta,v in zip(block,floor,strict=True):
            meta['zero_log_mse']=v
        for program, model in models.items():
            rgb, log=model.restore(packet,anchor)
            error=(log[:,(0,4)]-truth).double().square().mean((1,2,3,4)).tolist()
            mse=(rgb.mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3)).tolist()
            for meta, contrast, center in zip(block,error,mse,strict=True):
                np.testing.assert_allclose(center,saved[program][meta['route'],meta['frame']],atol=1.e-8,rtol=0)
                meta[program+'_log_mse']=contrast
                meta[program+'_rgb_mse']=center
        output.extend(block)
    if len(output)!=1155 or len({r['family'] for r in output})!=6:
        raise ValueError('Unexpected validation frames')
    write_rows(path,output)
    return output


def main():
    configure()
    data=Samples('validation')
    target=Targets(data)
    paths=[HERE/'photometric_diagnostic.py',ROOT/'registration.json',HERE/'latent-exposure/targets-registration.json']
    paths.extend(ROOT/'fits'/f'{program}-{arm}-{SEED}'/'best.pt' for program in PROGRAMS for arm in ARMS)
    save_json(DEST/'sources.json',{str(f.relative_to(HERE)):digest(f) for f in paths})
    result=[]
    for arm in ('full','rgb','path','path_commands','path_sensors'):
        measured=measure(data,target,arm)
        for old,new in [('center_ratio_rgb_mse','supervised_ratio_rgb_mse'),('center_ratio_log_mse','supervised_ratio_log_mse'),
                        ('zero_log_mse','supervised_ratio_log_mse')]:
            result.append(dict(arm=arm,before=old,after=new,**compare(mapping(measured,old),mapping(measured,new))))
        write_rows(DEST/'comparisons.csv',result)
        print(arm, result[-3:],flush=True)


if __name__=='__main__':
    main()
