"""Evaluate four-stage RGB publication times on each case's observed controller clock."""
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
SOURCES=('four-stage-rates-live-50hz-v1','four-stage-rates-live-slowall-v1')
IDS=np.arange(6,66)
TARGET=1000/30
GAINS=np.arange(81)/4


def quantile95(values):
    return float(np.quantile(values,.95,method='inverted_cdf'))


def replay(polls,ready):
    # A future frame cannot jump ahead of a still-running predecessor in this consumer.
    published=np.maximum.accumulate(ready)
    newest=np.searchsorted(published,polls,side='right')-1
    advanced=newest>np.r_[-1,newest[:-1]]
    selected=np.full(len(ready),-1,int)
    selected[newest[advanced]]=np.flatnonzero(advanced)
    return selected


def one(folder,route,arm):
    case=folder/'cases'/f'{route}-{arm}'
    events=json.loads((case/'events.json').read_text())
    with np.load(case/'wall-clock.npz') as z:
        epoch=float(z['epoch']);sim=z['time_s'];wall=(z['host_s']-epoch)*1000
    fr=events['frames'];act=events['acts']
    def host(records,field):
        return np.array([r[field]-epoch for r in records])*1000
    center=np.array([r['center_s'] for r in fr])*1000
    close=np.array([r['last_row_end_s'] for r in fr])*1000
    raw=host(fr,'raw_host');ready=host(fr,'ready_host')
    input_cut=host(fr,'post_cut_host')
    polls=host(act,'poll_host');applied=host(act,'applied_host')
    tick=np.array([a['tick'] for a in act]);np.testing.assert_array_equal(tick,np.arange(len(tick)))
    truth=np.full(len(fr),-1,int)
    for a in act:
        if a['selected'] is not None:truth[a['selected']]=a['tick']
    last_native=np.array([r['closed_native_s'] for r in fr])
    ix=np.searchsorted(sim,last_native-1e-9)
    np.testing.assert_allclose(sim[ix],last_native,rtol=0,atol=1e-8)
    assert np.all(wall[ix]<=raw+.002) and np.all(raw<=ready)
    latest=np.array([max([0.]+[1000*p[1] for p in r['post_packets'].values()]) for r in fr])
    assert np.all(latest<=input_cut+.002)
    cut=input_cut if arm.startswith('V') else latest
    floor=np.maximum.reduce([wall[ix],close,cut])
    assert np.all(floor<=ready+.002)
    floor=np.minimum(floor,ready)
    def score(selected):
        sel=selected[IDS]
        dt=np.full(len(IDS),np.inf)
        valid=sel>=0
        dt[valid]=applied[sel[valid]]-center[IDS[valid]]
        p=quantile95(dt)
        return dict(p95_ms=p if np.isfinite(p) else None,
                    timely=int(np.sum(dt<=TARGET+1e-8)),selected=int(valid.sum()),
                    earlier=int(np.sum(valid&(truth[IDS]>=0)&(sel<truth[IDS]))),
                    later=int(np.sum(valid&(truth[IDS]>=0)&(sel>truth[IDS]))))
    def run(t):
        return score(replay(polls,t))
    observed=score(truth)
    simulated=replay(polls,ready)
    summary=dict(observed=observed,replay=score(simulated),mismatch=int((truth[IDS]!=simulated[IDS]).sum()))
    actual_cost=ready-np.maximum(raw,input_cut)
    summary['instant_post']=run(np.maximum(raw,cut))
    summary['instant_raw_keep_post']=run(floor+actual_cost)
    summary['both_instant_same_inputs']=run(floor)
    summary['ideal_close_only']=run(close)
    sweep=[run(np.maximum(ready-ms,floor)) for ms in GAINS]
    summary['threshold_ms']=next((float(ms) for ms,r in zip(GAINS,sweep) if r['timely']>=57),None)
    deadlines=np.searchsorted(applied,center+TARGET+1e-8,side='right')-1
    assert np.all(deadlines[IDS]>=0)
    deadline=polls[deadlines]
    frames=[]
    for i in IDS:
        frames.append(dict(route=route,arm=arm,id=int(i),tick_used=int(truth[i]),
               last_tick_for_33ms=int(deadlines[i]),needs_advance_ms=max(0.,ready[i]-deadline[i]),
               close_before_cutoff_ms=deadline[i]-close[i],raw_before_cutoff_ms=deadline[i]-raw[i],
               physics_before_cutoff_ms=deadline[i]-wall[ix[i]],data_before_cutoff_ms=deadline[i]-latest[i],
               floor_before_cutoff_ms=deadline[i]-floor[i]))
    return summary,frames,sweep


def main():
    out={};frames=[];grid=[]
    for name in SOURCES:
        src=RUNS/name
        d=json.loads((src/'design.json').read_text());out[name]={}
        for route,arm in d['assignments']:
            summary,f,sweep=one(src,route,arm)
            out[name][f'{route}_{arm}']=summary|dict(route=route,arm=arm)
            frames.extend(dict(source=name,**x) for x in f)
            grid.extend(dict(source=name,route=route,arm=arm,advance_ms=ms,**x) for ms,x in zip(GAINS,sweep))
    (HERE/'results.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    for fname,rows in [('frame-budgets.csv',frames),('advance-grid.csv',grid)]:
        with (HERE/fname).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
