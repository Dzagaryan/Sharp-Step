from pathlib import Path
import json
p=Path(__file__).parent
d=json.loads((p/'results.json').read_text())
def stats(x):
    return None if x is None else (round(x['mean'],3),[round(a,3) for a in x['ci95']],x['blocks_won'],x['n'],x['blocks'])
for k in ('windows','with_reference','probes','verified','completed_cycles','spatial_capture_percent'):print(k,d[k])
print('consumer')
for k,x in d['absolute'].items():print(k,*[round(x[i]['mean'],2) for i in ('correct','false','reject')],d['pooled_counts'][k])
for k,x in d['difference'].items():print(k,*[stats(x[i]) for i in ('correct','false')])
for k,x in d['robustness'].items(): print(k,round(x['sensor']['mean'],3),round(x['motor']['mean'],3),stats(x['improvement']))
for k,x in d['regimes'].items():print(k,x['assigned'],*[stats(x[i]) for i in ('epe','consumer_correct','consumer_false')])
if (p/'timing.json').exists():
 x=json.loads((p/'timing.json').read_text());print('runtime',x['summary_ms'],'load',min(t['load'] for t in x['windows']),max(t['load'] for t in x['windows']))
if (p/'native/result.json').exists():
 x=json.loads((p/'native/result.json').read_text());print('native',[stats(x['absolute'][k]) for k in ('correct','false','reject')],x['timing_p50_p95'],x['individual_link_over_10ms'])
