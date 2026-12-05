"""Сводка трёх независимых контрастов и таблица каждого назначенного центра."""
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
MODES=('old','wide_fixed','wide_closed')
def read(p):return json.loads(p.read_text())
def delta(a,b,attr):
    return dict(won=sum(not x[attr] and y[attr] for x,y in zip(a,b,strict=True)),
                lost=sum(x[attr] and not y[attr] for x,y in zip(a,b,strict=True)))
def stats(rows):
    area=[r['area'] for r in rows];aim=[r['aim_error_deg'] for r in rows if r['area']>=25]
    return dict(frames=len(rows),visible=sum(r['cause']=='visible' for r in rows),
        geometric_center=sum(v>=25 for v in area),absent=sum(v==0 for v in area),area_median=float(np.median(area)),
        raw_correct=sum(r['raw_correct'] for r in rows),post_correct=sum(r['post_correct'] is True for r in rows),
        received=sum(r['actor_tick'] is not None for r in rows),used_correct=sum(r['used_correct'] is True for r in rows),
        used_angular_correct=sum(r['used_angular_correct'] is True for r in rows),
        cover=dict(sorted(Counter(r['cause'] for r in rows).items())),fine_area=sum(0<v<80 for v in area),
        aim_mean_deg=float(np.mean(aim)) if aim else None,shutters=dict(sorted(Counter(r['exposure_ms'] for r in rows).items())))
def main():
    design=read(ROOT/'design.json')
    docs={(s['clip_id'],m):read(ROOT/'scores'/(s['clip_id']+'-'+m+'.json')) for s in design['clips'] for m in MODES}
    ids=[s['clip_id'] for s in design['clips']]
    all_rows=[r for d in docs.values() for r in d['rows']]
    for r in all_rows:
        u=r['raw_u'] if r['mode']=='wide_fixed' else r['post_u']
        t=r['center'];focal=r['fx']
        good=u is not None and r['area']>=25
        r['centroid_error_original_px']=None if not good else abs(u-t)*276./focal
        r['centroid_error_deg']=None if not good else float(abs(np.degrees(np.arctan((u-191.5)/focal)-np.arctan((t-191.5)/focal))))
        r['native_center_to_motor_ms']=None if r['actor_tick'] is None else 1000*(r['actor_tick']/50.-(r['frame']+.5)/30)
    with (ROOT/'frames.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(all_rows[0]),lineterminator='\n');w.writeheader();w.writerows(all_rows)
    def groups(n,paths):
        r={m:[v for key in paths for v in docs[key,m]['rows'][:n]] for m in MODES}
        counts={m:stats(rows) for m,rows in r.items()}
        for k in ('post_correct','received','used_correct','used_angular_correct'):
            counts['wide_fixed'][k]=None
        a,b=r['old'],r['wide_fixed']
        paired=[(x['area'],y['area']) for x,y in zip(a,b,strict=True) if min(x['area'],y['area'])>=25]
        ratios=np.array([y/x for x,y in paired])
        before,after=r['old'],r['wide_closed']
        drops=[dict(route=x['route'],frame=x['frame'],old_area=x['area'],wide_area=y['area'],delta=y['area']-x['area'],ratio=y['area']/x['area']) for x,y in zip(a,b,strict=True) if x['area']>=25]
        errors={}
        for m,rr in r.items():
            px=[v['centroid_error_original_px'] for v in rr if v['centroid_error_original_px'] is not None]
            deg=[v['centroid_error_deg'] for v in rr if v['centroid_error_deg'] is not None]
            ages=[v['native_center_to_motor_ms'] for v in rr if v['native_center_to_motor_ms'] is not None]
            errors[m]=dict(centers=len(px),limit_original_px=20.,median_original_px=float(np.median(px)),p95_original_px=float(np.quantile(px,.95)),max_original_px=float(max(px)),p95_deg=float(np.quantile(deg,.95)),max_deg=float(max(deg)),sim_center_to_ack_p95_ms=float(np.quantile(ages,.95)) if ages else None)

        both=[(x['aim_error_deg'],y['aim_error_deg']) for x,y in zip(before,after,strict=True) if min(x['area'],y['area'])>=25]
        return dict(counts=counts,errors=errors,max_fixed_area_loss=min(drops,key=lambda v:v['delta']),max_fractional_area_loss=min(drops,key=lambda v:v['ratio']),fixed_raw_delta=delta(a,b,'raw_correct'),native_photon_delta=delta(before,after,'used_correct'),
                    both_supported=len(paired),paired_target_pixel_area_ratio_median=float(np.median(ratios)),
                    closed_common_aim=dict(n=len(both),original_mean_deg=float(np.mean([x for x,y in both])),
                                           wide_mean_deg=float(np.mean([y for x,y in both]))))
    total={str(n):groups(n,ids) for n in (60,72)}
    separately={k:groups(60,[k]) for k in ids}
    health={k:{m:{a:docs[k,m][a] for a in ('max_tilt_deg','min_body_height_m','first_different_actor_tick')} for m in ('old','wide_closed')} for k in ids}
    for rid in ids:
        for m in ('old','wide_closed'):
            src=ROOT if m=='wide_closed' else ROOT.parent/'north-star-moving-target-deadline-dev-v1'
            act=read(src/'cases'/(rid+'-base')/'branch.json')['applied']
            slab=[r for r in act if r['selected'] is not None and r['selected']<60]
            assert [v['selected'] for v in slab]==list(range(60))
            elapsed=slab[-1]['applied_host']-slab[0]['applied_host']
            health[rid][m]['host_59_actual_ack_intervals_s']=elapsed
            health[rid][m]['unpaced_realized_ack_hz']=59/elapsed
            health[rid][m]['unpaced_rtf_between_acks']=(slab[-1]['actual_sim_s']-slab[0]['actual_sim_s'])/elapsed
    # Первичный порог проверяется суммой фактических корректных обновлений, а не только геометрией.
    gate=total['60']['counts']['wide_closed']['used_correct']>=342
    out=dict(total=total,routes=separately,health=health,development_gate_342_of_360=gate)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
