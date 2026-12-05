"""Observed boundary at the last actual controller poll before selecting each frame."""
import time
import numpy as np
from receipts import H,D,read,save,keys
while not all((H/'cases'/f'{r}-{a}'/'finished.txt').exists() for r,a in D['assignments']):time.sleep(2)
phase={s['clip_id']:s['camera_phase_ms'] for s in D['clips']};results={};allrows={}
for rid,arm in D['assignments']:
    case=H/'cases'/f'{rid}-{arm}'
    d=read(case/'events.json');acts=d['acts'];frames=d['frames'];selected={v['selected']:v for v in acts if v['selected'] is not None}
    poll=np.array([v['poll_host'] for v in acts]);w=np.load(case/'wall-clock.npz');epoch=float(w['epoch'])
    buffer=results.setdefault(f'{phase[rid]}/{arm}',[]);rr={}
    for i in D['primary_frame_ids']:
        f=frames[i];a=selected.get(i);ready=f['ready_host'];first=int(np.searchsorted(poll,ready));c=epoch+f['center_s']
        val=dict(id=i,first_poll=first,selected=a['tick'] if a else None,same_first_poll=bool(a and a['tick']==first),ready_ms=(ready-c)*1000,
            prev_poll_margin_ms=None if a is None or a['tick']==0 else (ready-poll[a['tick']-1])*1000,
            after_ready_to_poll_ms=None if a is None else (a['poll_host']-ready)*1000)
        buffer.append(val);rr[i]=val
    allrows[(rid,arm)]=rr
agg={}
for key,vals in results.items():
    selected=[v for v in vals if v['selected'] is not None]
    before=[v['prev_poll_margin_ms'] for v in selected if v['prev_poll_margin_ms'] is not None]
    agg[key]=dict(assigned=len(vals),selected=len(selected),first_poll_hits=sum(v['same_first_poll'] for v in vals),previous_poll_margin_median_ms=float(np.median(before)),previous_poll_within_2ms=int(sum(0<m<=2 for m in before)),next_poll_wait_median_ms=float(np.median([v['after_ready_to_poll_ms'] for v in selected])))
cov={}
for ph in (0,5,10):
    for a,b in [('A','B-mid'),('B-mid','V-mid'),('A','V-mid')]:
        rows=[]
        for r in D['clips']:
            if r['camera_phase_ms']!=ph:continue
            l=allrows[(r['clip_id'],a)];h=allrows[(r['clip_id'],b)]
            for i in D['primary_frame_ids']:
                if l[i]['selected'] is None or h[i]['selected'] is None:continue
                rows.append((h[i]['ready_ms']-l[i]['ready_ms'],h[i]['selected']-l[i]['selected']))
        vals=np.asarray(rows)
        cov[f'{ph}/{a}/{b}']=dict(supported=len(rows),earlier_rgb=int((vals[:,0]>0).sum()),earlier_rgb_earlier_tick=int(((vals[:,0]>0)&(vals[:,1]>0)).sum()),earlier_rgb_same_tick=int(((vals[:,0]>0)&(vals[:,1]==0)).sum()),earlier_rgb_later_tick=int(((vals[:,0]>0)&(vals[:,1]<0)).sum()))
save(H/'polls.json',dict(groups=agg,paired=cov))
