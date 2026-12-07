"""Replay the prospective scorer against existing validation frames and frozen RGB controls, without opening test data."""
from unittest.mock import patch
import numpy as np
import torch

import choice_train as training
from candidate_confirmation import subset
from candidate_repeat import locations, ROOT as REPEAT
from choice_cache import ANCHOR
from data import read
from evaluate_study import metrics
from fourth_confirm import Systems
from fourth_models import MECHANISMS
from fourth_test_design import ROOT, model_paths
from screen import configure, SEEDS
from selection import digest
from shutter_visibility import rows
from study_data import ARMS, save_json, write_rows


@torch.inference_mode()
def run():
    configure()
    report=[]
    for seed in SEEDS:
        fit,bank,detail=locations(seed)
        training.ROOT=bank
        samples=training.Samples('historical')
        gen=read(REPEAT/'weights.json')['architecture']
        pairs=[(ANCHOR,'rgb'),('center_only','rgb'),('pixel_bounded','rgb'),('pixel_signed','rgb'),*((gen,a) for a in ARMS)]
        for n in MECHANISMS:
            for a in ARMS:
                if (ROOT/'fits'/f'{n}-{a}-{seed}'/'done.json').is_file():
                    pairs.append((n,a))
                    break
            if len(pairs)>9:
                break
        files={str(f):digest(f) for n,a in pairs for f in model_paths(n,a,seed)}
        with patch('fourth_confirm.comparisons',return_value=pairs):
            sys=Systems(dict(files=files),seed)
        expected={}
        diffs={p:[] for p in pairs}
        for n,a in pairs:
            path=(bank/'cache/historical/frames.csv' if n==ANCHOR else model_paths(n,a,seed)[-1].parent/'validation.csv')
            expected[n,a]={(r['route'],int(r['frame'])):float(r['mse']) for r in rows(path)}
        for off in range(0,len(samples.keys),2):
            keys=samples.keys[off:off+2]
            packet,_,target=samples.batch([(*k,0,0) for k in keys],'full')
            live=sys.anchor(packet)
            for n,a in pairs:
                result=sys.render(n,a,subset(packet,a),live)
                mse,_,_=metrics(result,target,False)
                for meta,x in zip(samples.metadata(keys),mse,strict=True):
                    diffs[n,a].append(abs(x-expected[n,a][meta['route'],meta['frame']]))
        for (n,a),err in diffs.items():
            if len(err)!=87 or max(err)>.025 or np.mean(err)>.003:
                raise ValueError(('Deployment mismatch',n,a,seed,len(err),max(err),np.mean(err)))
            report.append(dict(seed=seed,model=n,arm=a,frames=len(err),max_mse_difference=max(err),mean_mse_difference=np.mean(err)))
        del sys
    write_rows(ROOT/'prior-control-scorer-replay.csv',report)
    save_json(ROOT/'prior-control-scorer-replay.json',dict(comparisons=len(report),seeds=list(SEEDS),strong_validation_frames=87,
              largest_per_frame_difference=max(r['max_mse_difference'] for r in report),source=digest(ROOT.parent/'fourth_confirm.py')))


if __name__=='__main__':
    run()
