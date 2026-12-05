from pathlib import Path
import json,csv
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parent
STAGES={'new':['raw','post-ready','post-buffer','light','demand'],'dense-bgr':['raw','post-ready','light'],'dense-y':['raw','light'],
        'wire':['raw','post-ready','light','demand','light-2'],'adaptive-new':['demand-buffer']}
def stats(a,p):return float(np.percentile(a,p))
def write(name,rows):
    with (ROOT/name).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(stage,m):
    return {r['j']:r for p in (ROOT/'results'/stage).glob('*/'+m+'.json') for r in [json.loads(p.read_text())]}
def cluster(rows):
    means=np.array([np.mean([v for k,v in rows if k==b]) for b in range(8)])
    g=np.random.default_rng(693841);boots=means[g.integers(8,size=(20000,8))].mean(1)
    return [float(means.mean()),stats(boots,2.5),stats(boots,97.5)]
def same(a,b):
    assert a['path']==b['path'] and (a['pose'] is None)==(b['pose'] is None)
    if a['pose'] is not None:assert np.degrees((Rotation.from_rotvec(a['pose']).inv()*Rotation.from_rotvec(b['pose'])).magnitude())<1e-7
def main(stages=STAGES):
    wrows=[];srows=[];times=[];contrasts=[];pack=[];detail=[];blockrows=[]
    raw=load('new','raw');old=load('dense-bgr','raw')
    for stage in stages:
        for mode in STAGES[stage]:
            by=load(stage,mode);assert len(by)==24,(stage,mode,len(by))
            for j,v in by.items():
                if stage in ('dense-y','wire','adaptive-new') or (stage=='new' and mode in ('post-buffer','demand')):
                    canonical='light' if mode in ('demand','light-2','demand-buffer') else 'post-ready' if mode=='post-buffer' else mode
                    same(v,load('new',canonical)[j])
                if stage!='wire' and stage!='dense-bgr':
                    checks=json.loads((ROOT/'roi/new'/f"{v['b']}-{v['i']}.json").read_text())
                    for x,side in zip(v['source'],('left','right')):
                        assert all(checks[side][a]==z for a,z in x['crc'].items())
                        assert len(x['ids'])==len(set(x['ids'])) and sorted(x['ids'])==x['ids']
                    assert len(v['source'][0]['output'])==37
                rec={k:v[k] for k in ('b','i','j','path','angle','err','inverse','useful','receipt','drain','window_cpu_ms','all_cpu_ms','physical_window_ms')}
                wrows.append(dict(stage=stage,mode=mode,**rec))
            rr=list(by.values());n=len(rr);tphys=sum(r['physical_window_ms'] for r in rr)
            accepted=[r for r in rr if r['pose'] is not None]
            gains=cluster([(r['b'],raw[r['j']]['err']-r['err']) for r in rr])
            fr=[f['done_ms'] for r in rr for f in r['frames']]
            srows.append(dict(stage=stage,mode=mode,n=n,accepted=len(accepted),useful=sum(r['useful'] for r in rr),
                added_useful_against_optimized_raw=sum(r['useful'] and raw[r['j']]['pose'] is None for r in rr),mean_error=np.mean([r['err'] for r in rr]),
                gain_vs_y_raw=gains[0],low=gains[1],high=gains[2],med_receipt=stats([r['receipt'] for r in rr],50),p95_receipt=stats([r['receipt'] for r in rr],95),
                frame_p95=stats(fr,95),window_cpu_per_frame=sum(r['window_cpu_ms'] for r in rr)/(37*n),nominal_two_cpu_fraction=sum(r['window_cpu_ms'] for r in rr)/(2*tphys),
                all_cpu_per_selected_frame=sum(r['all_cpu_ms'] for r in rr)/(37*n),end_to_end_two_cpu_fraction=sum(r['all_cpu_ms'] for r in rr)/(2*sum(r.get('physical_with_warm_ms',r['physical_window_ms']) for r in rr)),
                p95_drain=stats([r['drain'] for r in rr],95),FIFO_drops=0))
            for b in range(8):
                br=[r for r in rr if r['b']==b]
                blockrows.append(dict(stage=stage,mode=mode,b=b,n=len(br),accepted=sum(r['pose'] is not None for r in br),useful=sum(r['useful'] for r in br),
                    at33=sum(r['receipt']<=100/3 and r['useful'] for r in br),error=np.mean([r['err'] for r in br])))
            for deadline in (10,100/3,100,500):
                on=[r for r in rr if r['receipt']<=deadline];err=lambda v:v['err'] if v['receipt']<=deadline else v['angle']
                times.append(dict(stage=stage,mode=mode,ms=deadline,n=n,received=len(on),accepted=sum(r['pose'] is not None for r in on),
                    useful=sum(r['useful'] for r in on),rescues_vs_raw_geometry=sum(r['useful'] and raw[r['j']]['pose'] is None for r in on),mean_scored_error=np.mean([err(r) for r in rr])))
                for cname,bas in [('optimized-raw',raw),('dense-bgr-raw',old)]:
                    if len(bas)!=n:continue
                    dif=cluster([(r['b'],err(bas[r['j']])-err(r)) for r in rr]);count=cluster([(r['b'],float(r['useful'] and r['receipt']<=deadline)-float(bas[r['j']]['useful'] and bas[r['j']]['receipt']<=deadline)) for r in rr])
                    contrasts.append(dict(stage=stage,mode=mode,baseline=cname,ms=deadline,error_gain=dif[0],low=dif[1],high=dif[2],success_rate_gain=count[0],success_low=count[1],success_high=count[2]))
            if stage!='wire':
                for ch,side in enumerate(('left','right')):
                    xs=[r['source'][ch] for r in rr]
                    pack.append(dict(stage=stage,mode=mode,side=side,offered=sum(x['counters']['offered'] for x in xs),offered_bytes=sum(x['offered_bytes'] for x in xs),
                        decoded=sum(len(x['ids']) for x in xs),decoded_bytes=sum(x['decoded_bytes'] for x in xs),output=sum(len(x['output']) for x in xs),
                        warm=sum(x['first']-x['access'] for x in xs),warm_bytes=sum(x['counters'].get('warm_bytes',0) for x in xs),compressed_fifo_max_bytes=max(x['counters'].get('buffer_bytes',0) for x in xs),
                        restore_calls=sum(x['cost'].get('restore_buffer_ms',0)>0 for x in xs),warm_cpu=sum(x['cost']['warm_thread_ms'] for x in xs)))
            else:
                detail.append(dict(mode=mode,n=n,image_bytes=sum(r['payload_bytes'] for r in rr),total_wire=sum(r['wire_bytes'] for r in rr),producer_ms_per_window=np.mean([r['producer_cpu_ms'] for r in rr]),
                    materialization_ms_per_window=np.mean([r['offline_materialization_cpu_ms'] for r in rr])))
    for name,rows in [('windows.csv',wrows),('summary.csv',srows),('deadlines.csv',times),('contrasts.csv',contrasts),('packets.csv',pack),('interface.csv',detail),('blocks.csv',blockrows)]:
        if rows:write(name,rows)
if __name__=='__main__':
    import sys
    main(sys.argv[1:] or STAGES)
