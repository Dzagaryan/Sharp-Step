"""Independent quality-matched comparator selection on measured per-frame actuator receipts."""
from pathlib import Path
import json,numpy as np
R=Path(__file__).resolve().parent;RUN=R.parent;LIVE=RUN/'north-star-wide-adc-phase-live-dev-v1';OPT=RUN/'north-star-wide-adc-phase-optics-dev-v1'
read=lambda p:json.loads(p.read_text())
SENSORS=('S0','S7','L0','L7');CMD=('C0','C7');ALL=SENSORS+CMD
CLOCKS=('scheduled_common','observed_common','observed_own')
BUDGET=1000/30
def encoded(x):
    if isinstance(x,list):return [encoded(v) for v in x]
    if isinstance(x,dict):return {k:encoded(v) for k,v in x.items()}
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not np.isfinite(x):return 'infinite' if x>0 else '-infinite' if x<0 else 'undefined'
    return x
def delta(a,b):return dict(epe=b['epe']-a['epe'],retention=a['retention']-b['retention'],full=a['full']-b['full'],crop=a['crop']-b['crop'])
def comparable(d):return bool(d['epe']>=-.020 and d['retention']>=-.03 and d['full']>=-.10 and d['crop']>=-.10)
def select(v,clock,rule):
    t=lambda a:v[a]['p95'][clock]
    ref_pool=[a for a in SENSORS if v[a]['pace'] and (rule!='budget' or t(a)<=BUDGET)]
    s=min(ref_pool,key=lambda a:(v[a]['epe'],a)) if ref_pool else None
    pool=[a for a in SENSORS if s and v[a]['pace'] and (rule=='without_budget' or t(a)<=BUDGET) and comparable(delta(v[a],v[s]))]
    fast=min(pool,key=lambda a:(t(a),a)) if pool else None
    cand={}
    for a in CMD:
        d=delta(v[a],v[s]) if s else None;speed=t(fast)-t(a) if fast else None
        appropriate=bool(d and d['epe']>=.020 and d['retention']>=-.030 and d['full']>=-.10 and d['crop']>=-.10)
        checks=dict(absolute=t(a)<=BUDGET,estimated_pace=v[a]['pace'],speed=None if speed is None else speed>=5,epe=None if d is None else d['epe']>=.020,
                    retention=None if d is None else d['retention']>=-.030,full=None if d is None else d['full']>=-.10,crop=None if d is None else d['crop']>=-.1)
        cand[a]=dict(gain_to_fast_ms=speed,quality_gain_to_strong=d,noninferior_to_fast=comparable(delta(v[a],v[fast])) if fast else None,
                     actual_p95=t(a),quality_ok=appropriate,checks=checks,joint=None if fast is None else all(checks.values()),verified_D=0,deadline_checks=None)
    return dict(reference_pool=ref_pool,strong=s,quality_eligible=pool,fast=fast,candidates=cand)
def extract(group,tag,g):
    n=g['primary']['common_sharp'];assert n>0 and g['primary']['supported_windows']==5
    out={}
    for a in ALL:
        low=g['primary']['arms'][a]['common']['post'];phot=g['photo'][a]['common']['post']
        path=LIVE/'cases'/f'{tag}-{a}';log=read(path/'events.json');ref=read(LIVE/'cases-scores'/f'{tag}-{a}.json')
        sel={x['selected']:x['applied_host'] for x in log['acts'] if x['selected'] is not None}
        with np.load(path/'wall-clock.npz') as w:t=w['time_s'];h=w['host_s'];epoch=float(w['epoch'])
        times={k:[] for k in CLOCKS};frames=log['frames'][:60];assert len(frames)==60
        for i,f in enumerate(frames):
            c=(i+.5)/30;own=f['center_s'];ack=sel.get(i,np.inf)
            times['scheduled_common'].append(1000*(ack-epoch-c))
            times['observed_common'].append(1000*(ack-np.interp(c,t,h)))
            times['observed_own'].append(1000*(ack-np.interp(own,t,h)))
        for k,refkey in zip(CLOCKS,('common_p95','common_observed_p95','observed_p95')):
            assert np.isclose(np.quantile(times[k],.95,method='higher'),ref[refkey],atol=1e-5,rtol=0)
        assert abs(phot['full']['first60']-ref['primary_psnr'])<1e-5 and abs(phot['crop8']['first60']-ref['primary_crop'])<1e-5
        out[a]=dict(epe=low['epe']['window_mean'],retention=low['retention']['window_mean'],full=phot['full']['first60'],crop=phot['crop8']['first60'],
                    times=times,receipts_primary=sum(i in sel for i in range(60)),eligible_frame_count=60,pace=ref['qualified'],support=n)
    return out
def aggregate(items,groups):
    v={}
    for a in ALL:
        rows=[items[k][a] for k in groups];x={q:float(np.mean([r[q] for r in rows])) for q in ('epe','retention','full','crop')}
        x['p95']={c:float(np.quantile(np.concatenate([r['times'][c] for r in rows]),.95,method='higher')) for c in CLOCKS}
        x.update(receipts=sum(r['receipts_primary'] for r in rows),primary=60*len(rows),support=sum(r['support'] for r in rows),pace=all(r['pace'] for r in rows),deadline_calibrated=0)
        v[a]=x
    return v
def main():
    grid=read(OPT/'grid.json');items={k:extract('all',k,v['all']) for k,v in sorted(grid.items())};groups={k:[k] for k in items}
    groups.update({r:[k for k in items if k.startswith(r)] for r in ('anticipate-01','anticipate-04')});groups['all']=list(items)
    scopes={}
    for key,labels in groups.items():
        v=aggregate(items,labels);sel={c:{r:select(v,c,r) for r in ('budget','without_budget','uncapped_ref_budgeted_fast')} for c in CLOCKS}
        scopes[key]=dict(cells=labels,metrics=v,selection=sel)
    tally={}
    for c in CLOCKS:
        tally[c]={}
        for rule in ('budget','without_budget','uncapped_ref_budgeted_fast'):
            rows=[scopes[cell]['selection'][c][rule] for cell in items]
            cand=[x['candidates'][a] for x in rows for a in CMD]
            tally[c][rule]=dict(eligible_reference_cells=sum(x['strong'] is not None for x in rows),eligible_fast_cells=sum(x['fast'] is not None for x in rows),
                                  testable=sum(x['joint'] is not None for x in cand),joint=sum(x['joint'] is True for x in cand),
                                  absolute=sum(x['checks']['absolute'] for x in cand),speed=sum(x['checks']['speed'] is True for x in cand),quality=sum(x['quality_ok'] for x in cand))
    out=dict(scopes=scopes,tally=tally)
    (R/'results.json').write_text(json.dumps(encoded(out),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
