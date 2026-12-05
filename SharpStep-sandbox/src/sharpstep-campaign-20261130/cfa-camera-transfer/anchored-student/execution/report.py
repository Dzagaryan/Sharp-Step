from collections import defaultdict
from pathlib import Path
import json
import numpy as np


HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def quant(x):return np.quantile(x,[.5,.95,.99]).tolist()
def summary(rows):
    warm=[v for v in rows if v['frame']>0];cold=[v for v in rows if not v['frame']]
    raw=np.array([v['raw_ready_to_rgb_rx_ms'] for v in rows]);source=np.array([v['source_due_to_rgb_rx_ms'] for v in rows])
    late=np.maximum(0,raw-100/3)
    v=dict(frames=len(rows),warm=len(warm),raw_all=quant(raw),raw_warm=quant([v['raw_ready_to_rgb_rx_ms'] for v in warm]),
        raw_cold=quant([v['raw_ready_to_rgb_rx_ms'] for v in cold]),source_all=quant(source),
        actual_source_release=quant([v['source_due_to_rgb_rx_ms']-v['source_jitter_ms'] for v in rows]),warm_cpu=quant([v['process_ms'] for v in warm]),
        output_transport_warm=quant([v['raw_ready_to_rgb_rx_ms']-v['process_ms'] for v in warm]),ready_from_release=quant([v['raw_ready_minus_due_ms'] for v in rows]),
        within_33_raw=int(sum(raw<=100/3)),within_33_released=int(sum(source<=100/3)),within_source_100=int(sum(source<=100)),
        lost_positive_lateness_p50_p95_max_ms=[] if not any(late) else [*np.quantile(late[late>0],[.5,.95]).tolist(),float(late.max())],
        changed_channels=sum(v['changed'] for v in rows),max_lsb=max(v['max_lsb'] for v in rows))
    if 'stages_ms' in warm[0]:
        v['op_active_warm']=quant([r['process_active_ms'] for r in warm])
        v['main_thread_active_warm']=quant([r['main_thread_active_ms'] for r in warm])
        v['wall_minus_active_warm']=quant([r['operator_wall_ms']-r['process_active_ms'] for r in warm])
        v['warm_stages']=np.quantile([r['stages_ms'] for r in warm],[.5,.95,.99],axis=0).T.tolist()
    return v

def main():
    grouped=defaultdict(list);gorder=defaultdict(list);seen=set()
    files=list((HERE/'records').glob('*/*.json'))
    if len(files)!=216:raise ValueError(f'{len(files)} of 216 benchmark windows')
    for p in files:
        r=read(p);k=(r['quota'],r['implementation'])
        key=r['group'],r['mission'],r['start'],r['light'],*k
        assert key not in seen;seen.add(key)
        for group in ('all',r['group']):
            grouped[(group,*k)].extend(r['rows'])
        gorder[k].append(r['order'])
    stats={'/'.join(k):summary(v) for k,v in grouped.items()}
    new=read(HERE.parent/'fresh/endpoint.json');old=read(HERE.parent/'endpoint.json')
    prev={}
    for k,data in [('dev',old),('fresh',new)]:
        for mode,groups in data['records'].items():
            sets=defaultdict(list)
            for label,rows in groups.items():
                sets['all'].extend(rows);sets[label.rsplit('-',1)[-1]].extend(rows)
                if k=='fresh':sets[label[:19]].extend(rows)
            prev[k+'/'+mode]={key:summary(rows) for key,rows in sets.items()}
    result=dict(stage_columns=['parent','registration_and_pack','residual_network','finish'],
        quantiles=[.5,.95,.99],counts=dict(windows=len(files),source_windows=18,frames=216*12),
        order_counts={'/'.join(k):np.bincount(v,minlength=3).tolist() for k,v in gorder.items()},
        groups=stats,primary_clock_comparison=prev)
    p=HERE/'results.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=1)+'\n');tmp.replace(p)
if __name__=='__main__':main()
