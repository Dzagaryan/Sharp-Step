"""Preserve, suppress or replace amplitudes above the historical direct-input normalization limit."""
from copy import copy
from pathlib import Path
import numpy as np

from study_data import HERE

ROOT=HERE/'telemetry-range'
MODES=('tail_average','tail_amplitude')
LIMIT=8.


def encode(values, mode, averages=None):
    if mode=='clipped':
        return np.clip(values,-LIMIT,LIMIT)
    if mode not in MODES:
        raise ValueError(mode)
    delta=np.log1p(np.maximum(np.abs(values)-LIMIT,0))
    if mode=='tail_average':
        delta=np.where(values>0,averages[1],averages[0])
    return np.where(np.abs(values)>LIMIT,np.sign(values)*(LIMIT+delta),values).astype('f4')


def standardized(data):
    sm,sd,cm,cd=data.bank.stats
    return ([(r.s-sm)/sd for r in data.routes],[(r.c-cm)/cd for r in data.routes])


def fit_means(banks):
    results=[]
    for bank in banks:
        x=np.concatenate(bank)
        delta=np.log1p(np.maximum(np.abs(x)-LIMIT,0))
        pair=[]
        for sign in (-1,1):
            flags=sign*x>LIMIT
            samples=flags.sum(0)
            total=(delta*flags).sum(0,dtype=np.float64)
            pair.append(np.divide(total,samples,out=np.zeros_like(total),where=samples>0))
        results.append(np.asarray(pair,dtype='f4'))
    return results


def transformed(original,banks,means,mode):
    out=copy(original)
    out.sensors,out.commands=([encode(x,mode,mean) for x in bank] for bank,mean in zip(banks,means,strict=True))
    for raw,encoded,baseline in zip(banks,(out.sensors,out.commands),(original.sensors,original.commands),strict=True):
        for x,v,base in zip(raw,encoded,baseline,strict=True):
            np.testing.assert_array_equal(np.clip(x,-LIMIT,LIMIT),base)
            inside=np.abs(x)<=LIMIT
            np.testing.assert_array_equal(v[inside],base[inside])
            if not np.isfinite(v).all():
                raise ValueError('Non-finite encoded packet')
    if out.paths is not original.paths or out.rotation is not original.rotation:
        raise ValueError('Camera trajectory must remain identical')
    return out


def weights(mode,arm,seed):
    if arm in ('rgb','path') or mode=='clipped':
        return HERE/'calibration/fits'/f'usr-{arm}-{seed}'/'best.pt'
    return ROOT/'fits'/f'{mode}-{arm}-{seed}'/'best.pt'
