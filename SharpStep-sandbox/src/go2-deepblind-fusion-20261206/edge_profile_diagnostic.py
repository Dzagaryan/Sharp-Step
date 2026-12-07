"""Measure reachable corrections when the central RGB reference selects one allowed edge action."""
import time
import numpy as np
import torch

from choice_cohorts import mapping
from convergence_validation import compare
from edge_profile_cache import ROOT, ProfileData
from edge_profiles import TILE, RECIPES, reconstruct
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows
from data import read


@torch.inference_mode()
def measure(data,src):
    records=[]
    for off in range(0,len(data.keys),3):
        ks=data.keys[off:off+3]
        picks=[(*k,0,0) for k in ks]
        _,anchor,target=data.batch(picks,'rgb')
        fields=data.profiles(picks,[src]*len(ks))
        target8=target.mul(255).round()
        truth=(anchor.mul(255).round()-target8).double().square().mean((1,2,3))
        block=data.metadata(ks)
        for row,v in zip(block,truth.tolist(),strict=True):
            row['base']=v
        for model in RECIPES:
            diff=(reconstruct(fields,model)-anchor[:,None])/3
            options=torch.cat((anchor[:,None],anchor[:,None]+diff,anchor[:,None]-diff),dim=1).clamp(0,1)
            err=(options.mul(255).round()-target8[:,None]).double().square().mean(2)
            bounds=err.reshape(len(ks),7,216//TILE,TILE,384//TILE,TILE).mean((3,5))
            tile=bounds.min(1).values.mean((1,2))
            pixel=err.min(1).values.mean((1,2))
            if torch.any(tile>truth+1.e-8) or torch.any(pixel>tile+1.e-8):
                raise ValueError('Nested sets of allowable choices violated')
            for row,t,p in zip(block,tile.tolist(),pixel.tolist(),strict=True):
                row[model+'_tile']=t
                row[model+'_pixel']=p
        records.extend(block)
    if len(records)!=len(data.keys):
        raise ValueError('Incomplete edge population')
    return records


def main():
    configure()
    dest=ROOT/'diagnostic'
    while not (ROOT/'geometry-design.json').is_file():
        time.sleep(10)
    files=(HERE/'edge_profile_diagnostic.py',ROOT/'geometry-design.json',ROOT/'protocol.txt')
    design={str(p.relative_to(HERE)):digest(p) for p in files}
    existing=dest/'design.json'
    if existing.is_file() and read(existing)!=design:
        raise ValueError('Diagnostic design changed')
    save_json(existing,design)
    output=[]
    for split in ('historical','validation'):
        while not (ROOT/'cache'/split/'complete.json').is_file():
            time.sleep(10)
        data=ProfileData(split,('rgb','path','truth'))
        by={}
        for src in ('rgb','path','truth'):
            path=dest/split/(src+'.csv')
            if not path.is_file():
                write_rows(path,measure(data,src))
            rec=rows(path)
            by[src,'base']=mapping(rec,'base')
            for mode in RECIPES:
                for choice in ('tile','pixel'):
                    col=mode+'_'+choice
                    by[src,col]=mapping(rec,col)
                    for bsrc,b in [(src,'base'), *([('rgb',col)] if src=='path' else [('path',col)] if src=='truth' else [])]:
                        output.append(dict(split=split,from_source=bsrc,to_source=src,before=b,after=col,
                                           **compare(by[bsrc,b],by[src,col])))
                    if mode=='edge_observed':
                        output.append(dict(split=split,from_source=src,to_source=src,before=col,after='edge_central_'+choice,
                                           **compare(by[src,col],by[src,'edge_central_'+choice])))
        write_rows(dest/'comparisons.csv',output)
        print(split,len(data.keys),len(output),flush=True)


if __name__=='__main__':
    main()
