"""Run without station access. Compare live C conversion and PRE against accepted simulator archives."""
import os,sys,json,importlib.util
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;RUNS=HERE.parent;sys.path.insert(0,str(RUNS/'north-star-shot-readout-dev-v1'))
from native_sensor import GainNoise,command,meter
sys.path.insert(0,str(RUNS/'north-star-photometric-gain-dev-v1'));from gain import sensor_counts,convert
def main():
    seed=171;im=np.random.default_rng(17).uniform(0,1,(216,384,3)).astype('f8');n=GainNoise(seed,1000,'serial',pin=False);checks=0
    for i,(m,lv,w) in enumerate([(8,50,32.),(20,5000,600.),(8,5000,16383.),(20,50,2500.),(8,200,255.5)]):
        levels=np.ones(24)*lv;n.prepare(i,m);a=n.controlled(im,i,m,lv*m/8,w);s,r,l=sensor_counts(im,seed,i,m,levels);b=convert(s,r,l,w);np.testing.assert_array_equal(a,b);assert meter(a)['q90']==np.quantile(a[:,:,1],.9);checks+=1
    n.close();cnt=0
    for f in (RUNS/'north-star-photometric-gain-dev-v1/scores').glob('*.json'):
        d=json.loads(f.read_text())
        for arm in ('auto-F8','auto-L'):
            rows=d['frames'][arm]
            for i,v in enumerate(rows):
                assert command(rows[i-2] if i>=2 else None,v['ms'],180.)==v['white'];cnt+=1
    assert cnt==1632
    (HERE/'preflight.json').write_text(json.dumps(dict(agc_sensor_exact_pixels=checks*im.size,archived_white_commands=cnt,cpu=sorted(os.sched_getaffinity(0))))+'\n')
if __name__=='__main__':main()
