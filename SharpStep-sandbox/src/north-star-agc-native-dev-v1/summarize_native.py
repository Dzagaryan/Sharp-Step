"""All assigned streams. Age originates at the observed optical center, not at ideal epoch."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def iv(v):
 x=np.array(v);m=float(x.mean()) if len(x) else None;ci=None
 if len(x)>1:
  w=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)));ci=[m-w,m+w]
 return dict(n=len(x),mean=m,ci=ci)
def q95(x):
 y=[np.inf if z is None else z for z in x];v=float(np.quantile(y,.95,method='inverted_cdf'));return v if np.isfinite(v) else None
def info(d):
 pace=d['pace'];ages=pace['observed_age_ms'];win=[w for w in d['video']['windows'] if not w['tail']];good=[w['scores']['available'] for w in win if w['eligible']]
 return dict(own_age_p95=q95(ages),zero_phase_age_p95=q95(d['common_age_ms']),digital_p95=q95(d['digital_ms']),close_to_pub_p95=q95(d['close_to_publish_ms']),psnr_full=float(np.mean(d['video']['quality_by_frame']['available']['full_db'])),psnr_crop=float(np.mean(d['video']['quality_by_frame']['available']['crop_db'])),epe=float(np.mean([w['epe'] for w in good])) if good else None,retention=float(np.mean([w['retention'] for w in good])) if good else None,eligible=pace['eligible'],geometry=d['geometry']['valid'],acks=sum(x is not None for x in ages),stop=d['stop'],deadline=d['last_safe'],positive=d['positive'],extra_cm=d['extra_cm'],timely=d['timely'],exact_twin=d['exact_twin'],false_frames=d['false_frames'],support_windows=len(good),tracks=sum(w['eligible'] for w in win),fps=pace['fps'],rtf=pace['rtf'],debt_p95=pace['debt_p95_ms'],debt_end=pace['terminal_debt_ms'],p95_period=pace['period_p95_ms'],selected8=d['programmed_ms'].count(8),fallback=len(d['program_fallback']),missing_history=len(d['source_misses']),pre_late=sum(x<0 for x in d['pre_margin_ms']),clip255=float(np.mean(d['sat'],0)[1]),min_program_margin_ms=min(d['pre_margin_ms']),coalesced=pace['extra_packets_in_shared_slot'])
def aggregate(root,base):
 d=read(base/'design.json');arr=[read(root/'scores'/('-'.join(row)+'.json')) for row in d['order']];states={x['route'] for x in arr};assert len(states)==4
 cases={'-'.join(x['row']) if 'row'in x else '-'.join([x['route'],x['branch'],x['arm'],x['kind']]):info(x) for x in arr}
 groups={};diff={};names=d['arms'];maps={(x['route'],x['kind'],x['arm']):x for x in arr}
 for kind in ['stop','go']:
  for arm in names:
   xs=[maps[s,kind,arm] for s in sorted(states)];infos=[info(x) for x in xs];ages=[y for x in xs for y in x['pace']['observed_age_ms']]
   groups[kind+'/'+arm]=dict(streams=4,eligible=sum(v['eligible'] for v in infos),acks=sum(v['acks'] for v in infos),own_p95=q95(ages),common_nominal_p95=q95([y for x in xs for y in x['common_age_ms']]),digital_p95=q95([y for x in xs for y in x['digital_ms']]),close_to_publish_p95=q95([y for x in xs for y in x['close_to_publish_ms']]),fps_mean=float(np.mean([v['fps'] for v in infos])),timely=sum(v['timely'] for v in infos),detected=sum(v['stop'] is not None for v in infos),positive=sum(v['positive'] for v in infos),go_or_early_false=sum(bool(v['false_frames']) for v in infos),extra_cm_mean=float(np.mean([v['extra_cm'] for v in infos])),clip255=float(np.mean([v['clip255'] for v in infos])),missing_signal=sum(v['missing_history'] for v in infos),fallback=sum(v['fallback'] for v in infos),p95_deadline_pass=q95(ages) is not None and q95(ages)<=1000/30,steady_and_acks=sum(v['eligible'] and v['acks']==102 for v in infos),tracking_support_windows=sum(v['support_windows'] for v in infos),tracks=sum(v['tracks'] for v in infos),quality={m:iv([v[m] for v in infos if v[m] is not None]) for m in ['psnr_full','psnr_crop','epe','retention']})
  for a in names:
   for b in names:
    if a==b:continue
    pairs=[(info(maps[s,kind,a]),info(maps[s,kind,b])) for s in sorted(states)]
    diff[kind+'/'+a+' vs '+b]={m:iv([(u[m]-v[m])*(-1 if m in ('epe','zero_phase_age_p95','own_age_p95','extra_cm') else 1) for u,v in pairs if u[m] is not None and v[m] is not None]) for m in ['zero_phase_age_p95','own_age_p95','extra_cm','psnr_full','psnr_crop','epe','retention']}
 components={};recovery={}
 for arm in names:
  xs=[x for x in arr if x['arm']==arm]
  components[arm]={m:q95([v for x in xs for v in x[m]]) for m in ['digital_ms','close_to_publish_ms','pre_ms','meter_ms','final_to_publication_ms']}
  for m in ['adc_to_final_ms','adc_to_ack_ms']:
   if m in xs[0]:components[arm][m]=q95([v for x in xs for v in x[m]])
  for x in xs:
   spec=next(v for v in d['clips'] if v['clip_id']==x['route']);c=(np.arange(102)+.5)/30-.006
   sw=spec['light_switch_s'];k0=int(np.searchsorted(c,sw));g=np.array(x['q90_green']);ok=(g>=135)&(g<=225)
   first=next((j for j in range(k0,100) if ok[j:j+3].all()),None)
   recovery['-'.join([x['route'],x['branch'],x['arm'],x['kind']])]=dict(first=first,delay_ms=(float(1000*(c[first]-sw)) if first is not None else None),first_seven_q90=g[spec['light_switch_frame']:spec['light_switch_frame']+7].tolist())
 allw=len(arr)*102;stats=dict(streams=len(arr),frames=allw,source_full_checked=sum(x['raw_rebuilt'] for x in arr),enh_full_checked=sum(x['enhanced_rebuilt'] for x in arr),poses=len(arr)*102*24,motor_writes=sum(x['actor_count'] for x in arr),recorded_acks=sum(v['acks'] for v in cases.values()),paced=sum(v['eligible'] for v in cases.values()),safe_mesh=sum(v['geometry'] for v in cases.values()),missing_own_source=sum(v['missing_history'] for v in cases.values()),pre_late=sum(v['pre_late'] for v in cases.values()),program_fallback=sum(v['fallback'] for v in cases.values()),joined_ticks=sum(v['coalesced'] for v in cases.values()))
 (root/'results.json').write_text(json.dumps(dict(counts=stats,cases=cases,groups=groups,contrasts=diff,component_p95_ms=components,exposure_recovery=recovery),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=HERE);a.add_argument('--base',type=Path,default=HERE);v=a.parse_args();aggregate(v.out,v.base)
