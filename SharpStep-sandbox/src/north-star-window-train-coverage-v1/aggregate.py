from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def metrics(cases,mode,previous=False):
    source=[[r['previous']] if previous else r['windows'] for r in cases]
    rows=[w for g in source for w in g]
    counts=[sum(w[mode]['eligible']>0 for w in g) for g in source]
    vals=[w[mode] for w in rows]
    return dict(routes=len(cases),windows=len(vals),supported_routes=sum(x>0 for x in counts),
            supported_windows=sum(x['eligible']>0 for x in vals),initial_nonempty_windows=sum(x['initial']>0 for x in vals),
            geometric_nonempty_windows=sum(x['geometric']>0 for x in vals),zero_near_pixels_in_first=sum(w['near_fraction_first']==0 for w in rows),
            initial=sum(x['initial'] for x in vals),geometric=sum(x['geometric'] for x in vals),eligible=sum(x['eligible'] for x in vals),
            distribution_supported_windows_per_route=dict(sorted(Counter(counts).items())),
            physical_near_pixel_fraction= float(np.mean([w['near_fraction_mean'] for w in rows])),
            zero_support_ids=[r['clip'] for r,n in zip(cases,counts) if n==0])

def main():
    cases=[read(p) for p in sorted((HERE/'cases').glob('*.json'))]
    assert len(cases)==len({r['seed'] for r in cases})==40
    oldmiss=[r for r in cases if r['previous']['neutral']['eligible']==0];assert len(oldmiss)==23
    summaries={}
    for m in ('neutral','original'):
        summaries[m]=dict(all=metrics(cases,m),previous=metrics(cases,m,True),
           previously_missing=metrics(oldmiss,m),previously_supported=metrics([r for r in cases if r not in oldmiss],m),
           by_profile={p:metrics([r for r in cases if r['profile']==p],m) for p in sorted({r['profile'] for r in cases})},
           by_surface={p:metrics([r for r in cases if r['surface']==p],m) for p in sorted({r['surface'] for r in cases})})
    allrows=[(r,w) for r in cases for w in r['windows']]
    comparison={k:sum((w['original']['eligible']>0,w['neutral']['eligible']>0)==condition for _,w in allrows) for k,condition in [('both',(True,True)),('original_only',(True,False)),('neutral_only',(False,True)),('neither',(False,False))]}
    reg=len(allrows);assert reg==480
    fields=['clip','seed','profile','surface','start','end','near_first_fraction','near_mean_fraction','orig_initial','orig_visible','orig_eligible','neutral_initial','neutral_visible','neutral_eligible']
    with (HERE/'all-windows.csv').open('w') as f:
        out=csv.writer(f);out.writerow(fields)
        for r,w in allrows:
            out.writerow([r[k] for k in ('clip','seed','profile','surface')]+[w[k] for k in ('start','end','near_fraction_first','near_fraction_mean')]+[w[m][k] for m in ('original','neutral') for k in ('initial','geometric','eligible')])
    with (HERE/'by-seed.csv').open('w') as f:
        out=csv.writer(f);out.writerow(['clip','seed','profile','surface','previous_start','previous_neutral_eligible','orig_supported','neutral_supported','orig_eligible','neutral_eligible'])
        for r in cases:
            a=metrics([r],'original');b=metrics([r],'neutral')
            out.writerow([r[k] for k in ('clip','seed','profile','surface')]+[r['previous']['start'],r['previous']['neutral']['eligible'],a['supported_windows'],b['supported_windows'],a['eligible'],b['eligible']])
    result=dict(routes=40,windows=reg,total_frames=6000,scored_frames=5760,validated_tail_frames=240,overlap_checked=480,
                totals=summaries,window_support_cross_tab=comparison,
                source_frame_npz_bytes=sum(r['source_frame_npz_bytes'] for r in cases),
                frame_arrays_uncompressed_bytes=sum(r['archive_arrays_uncompressed_bytes'] for r in cases),
                worker_process_peak_mib=max(r['cumulative_worker_peak_rss_mib'] for r in cases),
                mean_tail_near_pixel_fraction=float(np.mean([r['tail_near_fraction'] for r in cases])))
    save(HERE/'results.json',result)

if __name__=='__main__':main()
