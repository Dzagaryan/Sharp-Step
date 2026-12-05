"""Paired summaries per physical starting state; no frame-level confidence intervals."""
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import t
from common import HERE,read,write
METRICS=['epe_px192','retention','full_db','crop_db']
MODES=['fixed8','fixed20','L','S','F','B','motion-S','motion-F','meter']
PAIRS=[(b,a) for b in ['F','S','B','L','motion-F','meter'] for a in ['fixed8','fixed20','L','S','motion-S','B'] if a!=b]
def interval(vals):
    v=np.asarray(vals,float)
    if not len(v):return dict(n=0,mean=None,ci=None)
    avg=float(v.mean());h=None if len(v)<2 else float(t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)))
    return dict(n=len(v),mean=float(avg),ci=[avg-h,avg+h] if h is not None else None)
def selected(d,stage):
    j=d['mixed'];n=102
    starts=np.arange(0,96,12);ids=np.arange(n)
    if stage=='sliding':starts=np.arange(91)
    elif stage=='tail':starts=np.array([90]);ids=ids[90:]
    elif stage=='before':starts=starts[starts+11<j];ids=ids[:j]
    elif stage=='after':starts=starts[starts>j];ids=ids[j+1:]
    elif stage=='straddle':starts=starts[(starts<=j)&(starts+11>=j)];ids=ids[j:j+1]
    elif stage=='first6':starts=[];ids=ids[j:j+6]
    return starts,ids
def per(d,stage,post):
    starts,ids=selected(d,stage);w=[d['windows'][j] for j in starts];kept=[z for z in w if z['support']]
    scores={}
    for mode in MODES:
        tracker=[z['scores'][mode][post] for z in kept]
        tr=np.mean(tracker,axis=0).tolist() if kept else [None,None]
        photo=np.mean(np.asarray(d['photos'][mode][post])[ids],axis=0).tolist()
        scores[mode]=tr+photo
    return dict(windows=len(w),supported=len(kept),tracks=sum(v['support'] for v in kept),frames=len(ids),scores=scores)
def summarize(arr,stage,post):
    rows={'-'.join(d['row']):per(d,stage,post) for d in arr}
    states={}
    for name in sorted({d['row'][0] for d in arr}):
        records=[v for k,v in rows.items() if k.startswith(name+'-')]
        assert len(records)==2
        states[name]={}
        for m in MODES:
            # A state estimate is defined for a metric only if both assigned materials are defined.
            states[name][m]=[float(np.mean([r['scores'][m][i] for r in records])) if all(r['scores'][m][i] is not None for r in records) else None for i in range(4)]
    contrasts={}
    for b,a in PAIRS:
        vals={}
        for i,metric in enumerate(METRICS):
            dif=[(float(v[b][i])-v[a][i])*(-1 if i==0 else 1) for v in states.values() if v[b][i] is not None]
            vals[metric]=interval(dif)
        contrasts[b+'-'+a]=vals
    absolute={m:dict(zip(METRICS,[interval([v[m][i] for v in states.values() if v[m][i] is not None]) for i in range(4)])) for m in MODES}
    return dict(coverage={n:sum(r[n] for r in rows.values()) for n in ('windows','supported','tracks','frames')},paths=rows,states=states,absolute=absolute,contrasts=contrasts)
def response(d):
    centers=np.asarray(d['centers']);sw=d['switch'];mix=d['mixed'];target=(20 if d['after']==50 else 8);reference=np.array(d['schedules']['meter']);i0=int(np.searchsorted(centers,sw));after_counts=np.asarray(d['after_subsamples'])
    assert (after_counts[mix]>0).all() and (after_counts[mix]<24).all()
    out={}
    for m in MODES:
        ms=np.array(d['schedules'][m]);short=ms==8
        allgood=ms==target;first=next((i for i in range(i0,102) if allgood[i]),None)
        three=next((i for i in range(i0,100) if allgood[i:i+3].all()),None)
        fully=next(i for i,s in enumerate(ms) if after_counts[i,int(s==20)]==24)
        out[m]=dict(ms_at_mix_and_next5=ms[mix:mix+6].tolist(),desired_after_ms=target,wrong_at_mix_and_next5=int((ms[mix:mix+6]!=target).sum()),first_center_after_switch=i0,first_pure=fully,first_correct=first,first_three_start=three,first_correct_center_ms=float((centers[first]-sw)*1000) if first is not None else None,first_three_start_ms=float((centers[three]-sw)*1000) if three is not None else None,first_three_confirmed_ms=float((centers[three+2]-sw)*1000) if three is not None else None,wrong_all=int((ms!=reference).sum()),short=int(short.sum()),wrong_before=int((ms[:mix]!=reference[:mix]).sum()),wrong_after_pure=int((ms[mix+1:]!=target).sum()),different_S=int((ms!=d['schedules']['S']).sum()),different_L=int((ms!=d['schedules']['L']).sum()))
    return dict(mixed_frame=mix,registered_change_s=sw,from_e8=d['before'],to_e8=d['after'],after_samples_at_mixed_frame=after_counts[mix].tolist(),ack_unavailable_after_cold=sum(not v for v in d['F8_source_available'][2:]),fallback_changes={m:sum(x!=y for x,y in zip(d['schedules'][m],v,strict=True)) for m,v in d['F8_ack_constrained_choices'].items()},modes=out)
def main(root):
    arr=[read(p) for p in sorted((root/'scores').glob('*.json'))];assert len(arr)==8
    paths={'-'.join(d['row']):response(d) for d in arr}
    stats={}
    for direction,sub in [('both',arr),('up',[d for d in arr if d['after']==5000]),('down',[d for d in arr if d['after']==50])]:
        for post in ['Photon','raw','C']:
            for stage in ['all','before','after','straddle','first6','sliding','tail']:
                stats['/'.join([direction,post,stage])]=summarize(sub,stage,post)
    m=stats['both/Photon/all']['contrasts']
    gates={}
    for b,a in PAIRS:
        key=b+'-'+a;v=m[key]
        lower=[v[k]['ci'][0] for k in METRICS] if all(v[k]['ci'] is not None for k in METRICS) else [float('-inf')]*4
        gates[key]={'epe_superior':lower[0]>=.020,'epe_noninferior':lower[0]>=-.020,'retention':lower[1]>=-.03,'full':lower[2]>=-.1,'crop':lower[3]>=-.1,'overall_win':all(x>=th for x,th in zip(lower,[.020,-.03,-.1,-.1]))}
    slack=[(d['locks'][i]-s[3])*1000 for d in arr for proof in d['source'].values() for i,s in enumerate(proof) if s is not None]
    checks=dict(independent_initial_states=len({d['row'][0] for d in arr}),material_paths=len(arr),frame_centers=len(arr)*102,exact_live_f8_rgb_and_linear=len(arr)*102,physical_samples=len(arr)*102*2*24,decision_prefix_checks=len(arr)*102*5,own_i_minus2_crosschecks=len(slack),source_margin_ms_min=float(min(slack)),source_margin_ms_median=float(np.median(slack)),source_F8_ack_misses=sum(p['ack_unavailable_after_cold'] for p in paths.values()),fallback_schedule_change_counts={m:sum(p['fallback_changes'][m] for p in paths.values()) for m in 'LSFB'},cold_start20=8*4*2)
    write(root/'results.json',dict(checks=checks,transition=paths,quality=stats,primary_gates=gates))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=HERE);v=a.parse_args();main(v.out)
