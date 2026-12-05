from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import sys
import cv2
import torch

HERE = Path(__file__).resolve().parent
from optics import scored,study


def run(arg):
    keys,core,stage = arg
    os.sched_setaffinity(0,{core}); cv2.setNumThreads(1); torch.set_num_threads(1)
    net = study.main.iv.load_small()['cfa']
    source = study.BASE/('cfa-independent' if stage=='dev' else 'mosaic-fusion/confirm')
    folder = study.ROOT/'captures' if stage=='dev' else HERE/'captures'
    modes = ['scaled_0.5','scaled_0.75'] if stage=='dev' else ['fast','farneback',json.loads((HERE/'selection.json').read_text())['chosen']]
    for key in keys:
        case = f'{key:04}'
        for start in (38,98):
            target = HERE/'scores'/stage/case/f'{start}.json'
            if target.is_file():
                continue
            out = scored(case,start,source,folder,net,modes)
            if stage=='dev':
                old = json.loads((HERE.parent/'scores/dev'/case/f'{start}.json').read_text())['results']['1']
                for light,table in out.items():
                    for tag in ('fast','farneback'):
                        r = old[light][tag]
                        table[tag] = {k:r['regions'][k][:2] for k in ('full','moving_object')}
                        table[tag]['track'] = r['track']
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp = target.with_suffix('.tmp')
            tmp.write_text(json.dumps(out,allow_nan=False)+'\n'); tmp.replace(target)
            print(stage,case,start,flush=True)

if __name__=='__main__':
    stage = sys.argv[1]
    cases = list(range(1,16 if stage=='dev' else 25))
    cpus = (1,3,5,7)
    with ProcessPoolExecutor(len(cpus)) as pool:
        list(pool.map(run,[(cases[i::len(cpus)],cpu,stage) for i,cpu in enumerate(cpus)]))
