"""Summarize every scheduled frame, including late arrivals, stale buffers and motor omissions."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def quant(x):return np.quantile(x,[.5,.95,.99]).tolist()
def summary(rows):
    a=lambda k:np.array([r[k] for r in rows]);due,ready,start,end=a('due'),a('ready'),a('worker_start'),a('received')
    wait=(start-ready)*1e-6;raw=(end-ready)*1e-6;total=(end-due)*1e-6;service=(a('computed')-start)*1e-6;out=(end-a('computed'))*1e-6
    elapsed=(due[-1]-due[0])/1e9
    return dict(frames=len(rows),deadline_from_scheduled=int(sum(total<=100/3)),deadline_from_ready=int(sum(raw<=100/3)),
        psnr_own=float(a('own_psnr').mean()),psnr_available=float(a('active_psnr').mean()),buffer_same=int(sum(a('active_id')==a('i'))),
        raw_ms=quant(raw),scheduled_ms=quant(total),source_release_jitter_ms=quant((ready-due)*1e-6),worker_queue_ms=quant(wait),
        queue_depth_max=int(max(a('queue_behind_at_pick'))),worker_ms=quant(service),output_ms=quant(out),max_late_ms=float(max(0,total.max()-100/3)))

def stress():
    grouped=defaultdict(list);cases={};raws={};counts=defaultdict(int)
    for p in sorted((HERE/'records').glob('*.json')):
        r=read(p);s=r['source'];k=s.split('-')[0];q='1E' if r['cpu']==[22] else '1P';m=r['variant'];rows=r['rows']
        with np.load(HERE/'arrays'/(s+'.npz')) as ar:
            assert np.array_equal(ar['centers'],[v['original_center_s'] for v in rows]) and len(rows)==96
        assert np.all(np.diff([v['ready'] for v in rows])>0) and np.all(np.diff([v['received'] for v in rows])>0)
        crc=[v['raw_crc'] for v in rows];assert s not in raws or raws[s]==crc;raws[s]=crc;counts[s]+=1
        g=summary(rows);g['source_publication_fps']=(len(rows)-1)*1e9/(rows[-1]['ready']-rows[0]['ready'])
        g['tail_worker_queue_ms']=(rows[-1]['worker_start']-rows[-1]['ready'])*1e-6
        cases[s+'/'+q+'/'+m]=g;grouped['/'.join((k,q,m))].extend(rows)
    assert len(cases)==24 and set(counts.values())=={6}
    return dict(receipts=sum(v['frames'] for v in cases.values()),sources=list(raws),cases=cases,groups={k:summary(v) for k,v in grouped.items()})

def motor():
    sets=defaultdict(list);cases={};native={};orig={};src_crc={};targets={};seen=set();n=0;ticks=0
    for p in sorted((HERE/'motor').glob('*/*.json')):
        r=read(p);world,start,l,ms,adc,tag=r['job'];assert l==50 and ms==20 and adc==2
        k=world,start;key=world,start,tag;assert key not in seen;seen.add(key)
        c=[s['crc'] for s in r['stamps']];assert k not in src_crc or src_crc[k]==c;src_crc[k]=c
        assert k not in targets or targets[k]==r['point'];targets[k]=r['point']
        raw=[s['raw_crc'] for s in r['logs']];assert raw==c
        assert len(r['frames'])==12
        clocks={v['id']:v for v in r['stamps']};records={v['i']:v for v in r['logs']}
        for frame in r['frames']:
            i=frame['i'];d=clocks[i];w=records[i]
            frame['rgb_ms_from_full_read']=(w['rgb']-w['read'])*1e-6
            frame['rgb_ms_from_center']=(w['rgb']-d['center'])*1e-6
            frame['publisher_late_ms']=(d['entered']-d['due'])*1e-6
            available=[cmd for cmd in r['motor'] if cmd['fid']>=0 and cmd['recv']<=d['center']+1e9/30]
            assert frame['buf_fid']==(available[-1]['fid'] if available else -1)
            assert all(a['feature_recv'] is None or a['feature_recv']<=a['nominal'] for a in r['motor'])
        cases['/'.join(map(str,key))]=r['frames']
        sets[tag].extend(r['frames']);n+=12;ticks+=len(r['motor'])
        x=np.array([v['delta_native_rms_rad'] for v in r['motor']]);orig.setdefault(tag,[]).extend(x.tolist())
        native.setdefault(tag,[]).extend([v['recv']-v['wrote'] for v in r['motor']])
    assert len(seen)==144 and len(src_crc)==24 and n==1728
    groups={}
    for tag,frames in sets.items():
        vals=lambda col:np.array([r[col] for r in frames])
        ages=[r['age'] if r['age'] is not None else np.inf for r in frames]
        age=sorted(ages)[int(np.ceil(len(ages)*.95))-1]
        groups[tag]=dict(frames=len(frames),timely_own=int(sum(vals('fresh'))),own_psnr=float(vals('own_db').mean()),buffer_psnr=float(vals('buf_db').mean()),
            own_epe=float(vals('own_epe').mean()),applied_epe=float(vals('buf_epe').mean()),own_ret=float(vals('own_ret').mean()),
            applied_ret=float(vals('buf_ret').mean()),missing_own=sum(r['age'] is None for r in frames),unconditional_age_p95_ms=None if not np.isfinite(age) else float(age),
            center_to_rgb_ms=quant(vals('rgb_ms_from_center')),raw_to_rgb_ms=quant(vals('rgb_ms_from_full_read')),sender_late_ms=quant(vals('publisher_late_ms')),
            action_ticks=len(orig[tag]),changed_from_native=int(sum(np.array(orig[tag])>1e-6)),joint_pipe_ms=quant(np.array(native[tag])*1e-6))
    worlds=sorted({w for w,_ in src_crc})
    rng=np.random.default_rng(330217);draw=rng.integers(len(worlds),size=(12000,len(worlds)));pairs={}
    columns=['fresh','own_db','buf_db','own_epe','buf_epe','buf_ret']
    for quota in ('1E','1P'):
        per={}
        for tag in ('parent','original','optimized'):
            v=[]
            for w in worlds:
                frames=[r for start in (38,98) for r in cases[f'{w}/{start}/{quota}-{tag}']]
                v.append([np.mean([r[c] for r in frames]) for c in columns])
            per[tag]=np.asarray(v)
        pairs[quota]={}
        for tag in ('original','optimized'):
            diff=per[tag]-per['parent']
            pairs[quota][tag]=dict(candidate_minus_parent=diff.mean(0).tolist(),paired_mission_ci=np.quantile(diff[draw].mean(1),[.025,.975],axis=0).T.tolist(),
                positive_worlds=(diff>0).sum(0).tolist(),by_world=diff.tolist())
    return dict(cases=len(seen),images=n,received_12d=ticks,worlds=len(worlds),groups=groups,paired_columns=columns,ordered_worlds=worlds,paired=pairs)
def main():
    out=dict(stress=stress(),motor=motor());p=HERE/'results.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=1)+'\n');tmp.replace(p)
if __name__=='__main__':main()
