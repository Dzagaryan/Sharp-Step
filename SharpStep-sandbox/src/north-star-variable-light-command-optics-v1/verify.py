"""Independently integrate the mixed shutter with the original scalar-interface frame renderer."""
import numpy as np
from common import HERE,LIVE,read,write,digest
from score import LampWorld,FRACTIONS,motion,sensor

def verify(folder):
    results=[];design=read(LIVE/'design.json')
    for path in sorted((folder/'scores').glob('*.json')):
        d=read(path);row=d['row'];case=LIVE/'cases'/'-'.join(row);spec=next(v for v in design['clips'] if v['clip_id']==row[0])
        pose,*_=motion(case,np.asarray(d['centers']));w=LampWorld(spec['scene_seed'],row[-1],spec['signal_s'])
        for i in sorted({0,101,d['mixed']-1,d['mixed'],d['mixed']+1}):
            for m,ms in enumerate((8,20)):
                times=d['centers'][i]+FRACTIONS*(ms/1000);x,r=pose(times)
                levels=np.where(times<spec['light_switch_s'],spec['light_before'],spec['light_after'])
                linear=np.zeros((216,384,3),'f8')
                for t,p,rot,q in zip(times,x,r,levels,strict=True):
                    w.view.atlas=w.atlas['stop' if row[-1]=='stop' and t>=spec['signal_s'] else 'go']
                    w.view.paint(p,rot);linear+=w.view.linear.astype('f8')*(q/levels[0])
                if levels.max()!=levels.min():linear/=sum(levels)/(24*levels[0])
                linear/=24
                if digest(linear)!=d['exposure_hashes'][i][m][0]:raise ValueError([row,i,ms,'original renderer vs weighted kernel'])
                assert digest(sensor(linear,spec['scene_seed'],i,ms,levels))==d['exposure_hashes'][i][m][1]
                results.append([row,i,ms,int((levels==spec['light_after']).sum())])
    assert len(results)==80
    repeated=folder/'repeat/scores/light-switch-01-right-F8-stop.json';base=folder/'scores'/repeated.name
    assert repeated.read_bytes()==base.read_bytes()
    write(folder/'verification.json',dict(full_repeated_path_sha256=digest(base.read_bytes()),independent_reference_exposures=results,all_subsample_counts=80*24,alternative_GS20_mixed_checked=8,exact_linear_and_raw=True))
if __name__=='__main__':
    from argparse import ArgumentParser
    from pathlib import Path
    p=ArgumentParser();p.add_argument('--out',type=Path,default=HERE);v=p.parse_args();verify(v.out)
