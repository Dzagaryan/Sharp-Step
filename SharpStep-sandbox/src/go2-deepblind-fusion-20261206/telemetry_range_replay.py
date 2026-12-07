"""Check packet-to-RGB restoration, including the direct histories that exceeded the old input limit."""
import time
from pathlib import Path
import numpy as np
import torch

from calibrated_motion import DevelopmentInputs, SEED
from screen import configure
from shutter_visibility import rows
from study_data import ARMS, write_rows
from telemetry_range import ROOT, MODES, transformed, standardized, weights
from telemetry_range_restore import RangeRestorer


@torch.inference_mode()
def replay(data,mode):
    with np.load(ROOT/'training-means.npz') as z:
        adapted=transformed(data,standardized(data),(z['sensor'],z['command']),mode)
    flags=rows(ROOT/'validation-ranges.csv')
    marked={(r['route'],int(r['frame'])):r for r in flags}
    # Two frames per family, selected entirely from delivered data, covering the highest
    # numbers of clipped physical measurements and clipped command values in that family.
    cases=set()
    for family in sorted({r['family'] for r in flags}):
        possible=[(i,j) for i,j in data.new_hard if data.routes[i].r['family']==family]
        for field in ('command_values','sensor_values'):
            cases.add(max(possible,key=lambda k:int(marked[data.routes[k[0]].r['key'],k[1]][field])))
    result=[]
    samples=sorted(cases)
    for arm in ARMS:
        restorer=RangeRestorer(mode,arm)
        for i,j in samples:
            route=data.routes[i]
            path=Path(route.r['motion'])
            rec=restorer.open(path,path.parents[1]/'wire.json')
            image=route.x[j]
            packet=restorer.prepare(image,rec,(j+.5)/30)
            expected,_=adapted.batch([(i,j,0,0)],arm)
            for x,y in zip(packet,expected,strict=True):
                torch.testing.assert_close(x,y,rtol=0,atol=2e-6)
            reference=restorer.net(*expected)[0].clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()
            actual=restorer(image,rec,(j+.5)/30)
            err=np.abs(actual.astype('i2')-reference.astype('i2'))
            if err.max()>1:
                raise ValueError((mode,arm,route.r['key'],j,'RGB8 replay',err.max()))
            result.append(dict(arm=arm,family=route.r['family'],route=route.r['key'],frame=j,
                               max_abs_packet_difference=max((x-y).abs().max().item() for x,y in zip(packet,expected)),
                               max_rgb8_difference=err.max(),changed_channels=np.count_nonzero(err)))
    write_rows(ROOT/'packet-replay'/(mode+'.csv'),result)


def main():
    configure()
    data=DevelopmentInputs('development_validation')
    for mode in ('clipped',*MODES):
        while not all(weights(mode,a,SEED).is_file() and (weights(mode,a,SEED).parent/'done.json').is_file() for a in ARMS):
            time.sleep(20)
        if not (ROOT/'packet-replay'/(mode+'.csv')).is_file():
            replay(data,mode)


if __name__=='__main__':
    main()
