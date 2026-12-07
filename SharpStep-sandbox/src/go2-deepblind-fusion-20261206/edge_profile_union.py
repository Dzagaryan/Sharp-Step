"""Measure complementary edge fits and whether the correct motion explains their potential value."""
import time
import numpy as np
import torch

from choice_cohorts import mapping
from convergence_validation import compare
from edge_profile_cache import ROOT, ProfileData
from edge_profiles import TILE, extract, reconstruct
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows
from data import read

DEST=ROOT/'combined'


def donors(data):
    yy,xx=np.mgrid[TILE/2-.5:216:TILE,TILE/2-.5:384:TILE]
    points=np.stack((xx.flatten(),yy.flatten(),np.ones(xx.size))).astype('f4')
    length=[]
    for off in range(0,len(data.keys),16):
        mats=np.stack([data.data.paths[i][j] for i,j in data.keys[off:off+16]])
        uv=mats@points
        xy=uv[:,:,:2]/uv[:,:,2:3]
        length.extend(np.linalg.norm(np.diff(xy,axis=1),axis=2).sum(1).mean(1).tolist())
    families=np.array([r['family'] for r in data.metadata(data.keys)])
    length=np.array(length)
    result={}
    labels=data.metadata(data.keys)
    records=[]
    for idx,k in enumerate(data.keys):
        dist=np.abs(length-length[idx])
        dist[families==families[idx]]=np.inf
        pick=int(np.argmin(dist))
        if not np.isfinite(dist[pick]):
            raise ValueError('No other family for the donor control')
        result[k]=data.keys[pick]
        records.append(dict(**labels[idx],predicted_length=float(length[idx]),donor_route=labels[pick]['route'],
                            donor_frame=labels[pick]['frame'],donor_length=float(length[pick])))
    write_rows(DEST/data.split/'donors.csv',records)
    return result


@torch.inference_mode()
def measure(data):
    chosen=donors(data)
    rec=[]
    for off in range(0,len(data.keys),2):
        keys=data.keys[off:off+2]
        picks=[(*k,0,0) for k in keys]
        packet,anchor,target=data.batch(picks,'path')
        other=[chosen[k] for k in keys]
        wrong=torch.as_tensor(np.stack([np.stack((data.data.paths[i][j], data.data.rotation[i][j])) for i,j in other]),device='cuda')
        params={src:data.profiles(picks,[src]*len(keys)) for src in ('rgb','path','truth')}
        params['donor']=extract((*packet[:2],wrong,*packet[3:]))
        m=data.metadata(keys)
        best={}
        base=(anchor.mul(255).round()-target.mul(255).round()).double().square().mean(1)
        for src,description in params.items():
            diff=(reconstruct(description,'edge_central')-anchor[:,None])/3
            options=torch.cat((anchor[:,None],anchor[:,None]+diff,anchor[:,None]-diff),dim=1)
            err=(options.clamp(0,1).mul(255).round()-target[:,None].mul(255).round()).double().square().mean(2)
            indexes=err.reshape(len(keys),7,216//TILE,TILE,384//TILE,TILE).mean((3,5))
            best[src,'tile']=indexes.min(1).values
            best[src,'pixel']=err.min(1).values
        for size in ('tile','pixel'):
            for src in ('path','truth','donor'):
                best['rgb+'+src,size]=torch.minimum(best['rgb',size],best[src,size])
        for r,v in zip(m,base.mean((1,2)).tolist(),strict=True):
            r['base']=v
        for (src,size),e in best.items():
            for r,v in zip(m,e.mean((1,2)).tolist(),strict=True):
                r[src+'_'+size]=v
        rec.extend(m)
    dest=DEST/data.split/'frames.csv'
    write_rows(dest,rec)
    return rows(dest)


def main():
    configure()
    sources=(HERE/'edge_profile_union.py',ROOT/'geometry-design.json',DEST/'protocol.txt')
    design={str(p.relative_to(HERE)):digest(p) for p in sources}
    lock=DEST/'design.json'
    if lock.is_file() and read(lock)!=design:
        raise ValueError('Combined profile analysis changed')
    save_json(lock,design)
    summary=[]
    for split in ('historical','validation'):
        while not (ROOT/'diagnostic'/split/'truth.csv').exists():
            time.sleep(10)
        data=ProfileData(split,('rgb','path','truth'))
        dest=DEST/split/'frames.csv'
        records=rows(dest) if dest.is_file() else measure(data)
        for size in ('tile','pixel'):
            by={n:mapping(records,n+'_'+size) for n in ('rgb','path','truth','donor','rgb+path','rgb+donor','rgb+truth')}
            by['base']=mapping(records,'base')
            for n in ('rgb','path','truth'):
                previous=mapping(rows(ROOT/'diagnostic'/split/(n+'.csv')),'edge_central_'+size)
                if previous.keys()!=by[n].keys():
                    raise ValueError('Mismatched geometry population')
                np.testing.assert_allclose([by[n][k] for k in previous],list(previous.values()),rtol=0,atol=1.e-9)
            for b,a in (('base','rgb+path'),('rgb','rgb+path'),('path','rgb+path'),('rgb+donor','rgb+path'),
                        ('rgb+path','rgb+truth'),('donor','path')):
                summary.append(dict(split=split,choice=size,before=b,after=a,**compare(by[b],by[a])))
        write_rows(DEST/'comparisons.csv',summary)
        print(split,len(records),flush=True)


if __name__=='__main__':
    main()
