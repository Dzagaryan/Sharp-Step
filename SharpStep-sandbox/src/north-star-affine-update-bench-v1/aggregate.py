"""Exact finite-run statistics, preserving route, pass and ROI-count denominators."""
from pathlib import Path
import argparse
import json
import numpy as np
from data import write

def load(path):
    return json.loads(path.read_text())

def stats(values):
    values=np.asarray(values,dtype=np.float64)/1e6
    return dict(n=len(values),p50=float(np.median(values)),p95=float(np.quantile(values,.95)),maximum=float(values.max()))

def summarize(rows):
    return {
        'update_ms':stats([f[0] for r in rows for f in r['frames']]),
        'rgb_to_xy_ms':stats([f[1] for r in rows for f in r['frames']]),
        'rgb_to_xy_process_ms':stats([f[2] for r in rows for f in r['frames']]),
        'first_update_ms':stats([r['frames'][0][0] for r in rows]),
        'rgb_init_ms':stats([r['rgb_init_ns'] for r in rows]),
        'init_ms':stats([r['init_ns'] for r in rows]),
        'close_ms':stats([r['close_ns'] for r in rows]),
    }

def main(bdir,out):
    allrows={};hashes={};gains={};detail={}
    for n in [1,2,4]:
        ref=load(bdir/f'timing-{n}.json');rows=ref['rows']
        allrows[n]=dict(start=ref['start_utc'],end=ref['end_utc'],affinity=ref['affinity'],modes=ref['modes'])
        detail[n]={};gains[n]={}
        for r in rows:
            key=(r['clip'],r['arm'],r['n'])
            assert hashes.setdefault(key,r['hash'])==r['hash']
        for mode in ref['modes']:
            x=[r for r in rows if r['mode']==mode]
            detail[n][mode]={}
            for group,predicate in [('many',lambda r:r['n']>1),('one',lambda r:r['n']==1)]:
                y=[r for r in x if predicate(r)]
                assert len(y)==3*27 and all(len(r['frames'])==11 for r in y)
                detail[n][mode][group]=dict(all=summarize(y),
                    by_roi={str(k):summarize([r for r in y if r['n']==k]) for k in sorted(set(r['n'] for r in y))},
                    by_pass={str(k):summarize([r for r in y if r['pass_id']==k]) for k in [1,2,3]},
                    by_arm={k:summarize([r for r in y if r['arm']==k]) for k in ['F8','S','P']})
        for group in ['many','one']:
            pick=lambda m:detail[n][m][group]['all']['update_ms']['p95']
            refmode=min([m for m in ref['modes'] if m!='batched'],key=pick)
            baseline=pick(refmode);fast=pick('batched')
            passes=[detail[n][refmode][group]['by_pass'][str(i)]['update_ms']['p95']-detail[n]['batched'][group]['by_pass'][str(i)]['update_ms']['p95'] for i in [1,2,3]]
            gains[n][group]=dict(faster_reference=refmode,reference_p95_ms=baseline,candidate_p95_ms=fast,gain_ms=baseline-fast,
                                    gain_pc=(1-fast/baseline)*100,pass_gains_ms=passes,registered_win=bool(fast<=.90*baseline and min(passes)>0))
    assert len(hashes)==54
    write(out,dict(inputs_and_timestamps=allrows,frame_duration_comparison=gains,statistics=detail,
                   matched_end_to_end_output_hashes_all_modes=len(hashes)))
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('input',type=Path);q.add_argument('output',type=Path);args=q.parse_args();main(args.input,args.output)
