from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import json
import os
import sys
import time
import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT.parent


def include(name,file):
    spec = importlib.util.spec_from_file_location(name,file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


main = include('paired_dynamic_optics',ROOT/'evaluate.py')
diagnostic = include('true_moving_geometry',ROOT/'motion-models/score.py')
from flow import outputs
sys.path.insert(0,str(BASE/'mosaic-fusion/learned'))
from scorer import BurstScorer
from fuse import inside


def score(job):
    cases,core,stage = job
    os.sched_setaffinity(0,{core}); cv2.setNumThreads(1); torch.set_num_threads(1)
    nets = main.iv.load_small()
    peer = BurstScorer(1)
    cfg = json.loads((BASE/'mosaic-fusion/selection.json').read_text())
    if stage == 'holdout':
        while not (HERE/'selection.json').is_file():
            time.sleep(2)
        sel = json.loads((HERE/'selection.json').read_text())
        modes = sorted({'fast',sel['flow']})
    else:
        modes = ['fast','fine','medium','farneback']
    for case in cases:
        key = case['clip_id']
        source = BASE/'cfa-independent'
        with np.load(source/'motion'/f'{key}.npz') as ar:
            sensors = main.dev.bank.reference.sensors(ar)
        starts = json.loads((source/'images'/key/'complete.json').read_text())['windows']
        for start in starts:
            file = ROOT/'captures'/key/f'{start}.npz'
            out = HERE/'scores'/stage/key/f'{start}.json'
            if out.is_file():
                continue
            while not file.is_file():
                time.sleep(2)
            result = {}
            with np.load(file) as ar:
                clock = ar['centers']; pos = ar['pos']; rot = ar['rot']
                direction = ar['world_displacement_direction']; rates = ar['rates']
                for scenario in (0,1):
                    gt = ar[f'sharp_{scenario}']; depth = ar[f'depth_{scenario}']; ids = ar[f'ids_{scenario}']
                    fg = ids == 5
                    regions = dict(full=np.ones_like(fg),moving_object=fg,background=~fg,
                                   newly_visible=main.disoccluded(pos,rot,depth,ids))
                    actual = [diagnostic.scene_map(pos,rot,depth,ids,clock,direction,rates[scenario],j,j-1) for j in range(1,len(clock))]
                    anchors,cnt,n = main.field_tracks(gt,depth,ids,pos,rot,clock,direction,rates[scenario],True)
                    groups = {}
                    for l,ms in main.LEVELS:
                        code = ar[f'raw_{scenario}_{l}']
                        raw = main.to8(main.iv.corrected(code))
                        _,aware = main.stream(raw,l,ms)
                        base = main.dev.ev.output(nets['cfa'],aware,l,ms,'video')
                        single = main.dev.ev.output(nets['spatial'],aware,l,ms,'rgb')
                        guide,direct = aware[...,3:6].copy(),aware[...,:3].copy()
                        rows = {}
                        def measure(image):
                            obs = main.score_image(image,gt,regions)
                            gs = [cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in image]
                            tr = main.dev.ev.previous.measure_trajectories(gs,anchors,n)['standard']['all'] if n else {}
                            return dict(regions=obs, track=dict(initial=cnt,visible_all=n,**tr))
                        for mode in modes:
                            thresholds = (.5,1.,2.) if mode=='fast' else ()
                            begin = time.perf_counter()
                            preds,maps = outputs(base,single,raw,direct,guide,clock,sensors,l,ms,cfg,mode,thresholds)
                            elapsed = (time.perf_counter()-begin)*1000/len(clock)
                            for tag,image in preds.items():
                                rows[tag] = measure(image)
                            flow_error = {}
                            for region in ('full','moving_object','background'):
                                total = 0.; count = 0
                                for j,(truth,valid) in enumerate(actual,1):
                                    mask = (valid>0)&regions[region][j]&inside(truth)
                                    err = np.linalg.norm(maps[j,j-1]-truth,axis=-1)
                                    total += err[mask].sum(dtype='f8')
                                    count += int(mask.sum())
                                flow_error[region] = [total,count]
                            rows[mode].update(flow_error=flow_error,processing_ms=elapsed)
                        strong = peer.predict_sequence(code,l,ms,('rgb',))['rgb']
                        for tag,value in [('base',base),('spatial',single),('burst_rgb',strong)]:
                            rows[tag] = measure(value)
                        groups[l] = rows
                    result[scenario] = groups
            out.parent.mkdir(parents=True,exist_ok=True)
            tmp = out.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(route=key,start=start,results=result),allow_nan=False)+'\n')
            tmp.replace(out)
            print(stage,key,start,flush=True)


if __name__ == '__main__':
    stage = sys.argv[1]
    bank = json.loads((BASE/'cfa-independent/design.json').read_text())['clips']
    cases = bank[:15] if stage=='dev' else bank[15:30]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(score,[(cases[i::4],core,stage) for i,core in enumerate((16,18,20,22))]))
