from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def rd(p):return json.loads(p.read_text())
def row(vals):return '| '+' | '.join(str(x) for x in vals)+' |'
modes=['Photon','RGB','Gyro']
routes=[c['clip_id'] for c in rd(HERE.parent/'design.json')['clips']]
records=[rd(p) for p in (HERE/'runs').glob('*/*/*/metrics.json')]
assert len(records)==36
def merge(rr):
    n=sum(r['assigned'] for r in rr);ap=sum(r['applied'] for r in rr)
    def weighted(k):return sum(r['applied_optics'][k]*r['applied'] for r in rr)/ap
    def sums(k):return sum(r['applied_optics'][k] for r in rr)
    ages=np.sort([np.inf if x is None else x for r in rr for x in r['fresh_ages_ms']])
    ticks=sum(r['n_ticks'] for r in rr)
    return dict(n=n,used=ap,ontime=sum(r['ontime'] for r in rr),selected=sum(r['selected'] for r in rr),
        p95_ms=float(ages[int(np.ceil(.95*len(ages)))-1]),mean_gain_db=weighted('delta_mean_db'),
        pooled_gain_db=float(-10*np.log10(sums('chosen_mse_sum')/sums('photon_mse_sum'))),
        tick_target_mae=float(np.mean([r['host_command_mae_to_latest_closed_yaw_rad_s'] for r in rr])),
        same_selected_photon_mae=float(np.mean([r['same_applied_frames_photon_mae_to_latest_closed_rad_s'] for r in rr])),
        tick_optical_gain=float(np.mean([r['repeated_last_image_mean_psnr_delta'] for r in rr])),
        exact=sum(r['sel_reproduced_exact'] for r in rr),ticks=ticks,held=sum(r['holds_after_start'] for r in rr))
def by(mode,route=None,block=None):
    return merge([r for r in records if r['mode']==mode and (not route or r['route']==route) and (not block or r['block']==block)])
summ={m:by(m) for m in modes}
L=['# Exposure close to steering-command receipt on one host clock','',
'When prerecorded 30 Hz images were released at shutter close on an actual monotonic clock, all 1,296 intended exposures reached a real OS pipe receiver within 33⅓ ms of the scheduled center. The frozen RGB and gyro students replaced the mandatory Photon output on 20/432 and 22/432 exposures. Mean frame PSNR rose by 0.0095 and 0.0173 dB over the same raw Photon inputs. A standing question is whether the additional detail helps steering. Against the most recent closed-frame target, the gyro arm had slightly larger average absolute yaw error.','',
'The input is the six native Photon closed-loop camera and gyro traces, replayed twice in reversed case/method order. These contain 216 distinct exposures. The producer released RAW and one real recorded 200 Hz gyro packet only at their scheduled timestamps. The actor considered only packets actually received by shutter close. The independent sink received a binary command on a pipe at each of 64 scheduled 50 Hz opportunities. The producer, consumer+mandatory filter and sink shared CPU 2. The optional full-frame network and gyro preparation used CPUs 4 and 6. The consumer ran the production target-color detector. The earlier native experiment verifies motor writes. This experiment isolates post-acquisition transport and compute, with no dynamics, physical motor or actual camera bus.','',
row(['Arm','Intended / on time','Nearest-rank host p95 ms','Enhanced / applied','ΔPSNR mean / pooled dB','Last-frame-carried ΔPSNR dB','Tick yaw MAE rad/s','Same chosen IDs with Photon yaw MAE']),row(['---']*8)]
for m,d in summ.items():
    L.append(row([m,f"{d['n']} / {d['ontime']}",f"{d['p95_ms']:.3f}",f"{d['selected']}/{d['used']}",f"{d['mean_gain_db']:+.4f} / {d['pooled_gain_db']:+.4f}",f"{d['tick_optical_gain']:+.4f}",f"{d['tick_target_mae']:.5f}",f"{d['same_selected_photon_mae']:.5f}"]))
L+=['','The tick measure includes held output. At each sink write the last accepted image ID determines output yaw, which is compared with the independently rendered box center of the newest exposure scheduled to have closed at that tick. Differences in which frame reached the first actor check affect the result. The final column uses exactly those same IDs and recomputes Photon yaw; the true control-independent input is identical throughout. All 42 optional image arrays were reproduced byte-for-byte with the frozen portable scorer on the original RAW and actually received sensor prefix.','',
row(['Case','Repeat','Enhanced RGB / gyro (of 36 each)','ΔPSNR RGB / gyro dB','Sink p95 Photon / RGB / gyro ms','Last actual frame ΔPSNR RGB / gyro dB']),row(['---']*6)]
lookup={(r['route'],r['block'],r['mode']):r for r in records}
for rt in routes:
    for b in (1,2):
        rr=[lookup[rt,b,m] for m in modes]
        L.append(row([rt,b,' / '.join(str(r['selected']) for r in rr[1:]),' / '.join(f"{r['applied_optics']['delta_mean_db']:+.4f}" for r in rr[1:]),' / '.join(f"{r['p95_ms']:.2f}" for r in rr),' / '.join(f"{r['last_actually_used_frame']['delta_mean_db']:+.4f}" for r in rr[1:])]))
L+=['','Across individual 1.2 s runs the median interval from actual RAW receipt to arbitration and the worker inference + detector durations show why most optional results missed the first eligible tick. All arms were subject to the same raw publication and intended 50 Hz phases. On a coincident raw/tick, servicing the mandatory filter in the reader process can shift the actual command write by a few milliseconds. An independently isolated hard-real-time actor could make a different choice. Predicting its schedule would require another measured implementation.','',
row(['Arm','P50 RAW receipt→first actor, range ms','P50 worker compute, range ms','P95 RAW arrival jitter, range ms','P95 actor write jitter, range ms','P95 pipe write→read, range ms','P95 last accepted image age incl. holds, range ms']),row(['---']*7)]
def ran(v):
    a=[q for q in v if q is not None]
    return f'{min(a):.2f}–{max(a):.2f}' if a else '—'
for m in modes:
    rr=[r for r in records if r['mode']==m]
    L.append(row([m]+[ran([r[k] for r in rr]) for k in ('raw_to_act_arbitration_p50_ms','worker_p50_ms','raw_jitter_p95_ms','write_jitter_p95_ms','sink_ipc_p95_ms','held_and_fresh_age_p95_ms')]))
case={rt:{m:by(m,rt) for m in modes} for rt in routes};rng=np.random.default_rng(930221)
ix=rng.integers(0,len(routes),(20000,len(routes)))
contrasts={}
for a,b in [('Gyro','Photon'),('RGB','Photon'),('Gyro','RGB')]:
    result={}
    for k in ['mean_gain_db','tick_target_mae']:
        x=np.asarray([case[rt][a][k]-case[rt][b][k] for rt in routes])
        result[k]=dict(mean=float(x.mean()),interval=np.quantile(x[ix].mean(axis=1),[.025,.975]).tolist(),case_differences=x.tolist())
    contrasts[a+' - '+b]=result
def cfmt(v,k):
    z=v[k];l,h=z['interval'];return f"{z['mean']:+.5f} [{l:+.5f}, {h:+.5f}]"
L+=['','### Paired case-level contrasts','',
'Both scheduling repeats are averaged within case. Percentile intervals resample the six route/surface cases 20,000 times and are descriptive with six short simulated scenes. For yaw an increase is worse. The same route images and nominal phases were reused by all policies.','',
row(['Contrast','Optical Δ mean dB [95%]','Tick yaw MAE Δ rad/s [95%]']),row(['---']*3)]
for k,v in contrasts.items():L.append(row([k,cfmt(v,'mean_gain_db'),cfmt(v,'tick_target_mae')]))
L+=['','A guarantee of timely steering and a high rate of fresh enhanced pixels are independent requirements. Here the inexpensive mandatory path delivered the timing result. The measured paid-for optical gain remained small and there is no demonstrated downstream steering benefit. For the native end-to-end robot timings, see [native report](../README.md). The [pre-outcome protocol](PROTOCOL.md), [publisher/sink](io_process.py), [live actor](replay.py), [independent pixel verification](score.py), [case-level values](summary.json), and [all actual writes and reads](runs/) support replay.']
(HERE/'summary.json').write_text(json.dumps(dict(aggregate=summ,by_case=case,paired_case_contrasts=contrasts,records=records),indent=1,allow_nan=False)+'\n')
(HERE/'README.md').write_text('\n'.join(L)+'\n')
