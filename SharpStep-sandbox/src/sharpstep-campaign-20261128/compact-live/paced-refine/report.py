import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
ROOT=H.parent
rd=lambda p:json.loads(p.read_text())
rs=[rd(p) for p in (H/'runs').glob('*/*/*/metrics.json')]
assert len(rs)==36
modes=['Photon','RGB','Gyro'];pols=['First','Revise']
routes=[v['clip_id'] for v in rd(ROOT/'design.json')['clips']]
def line(arr):return '| '+' | '.join(map(str,arr))+' |'
def aggregate(items):
    def sumk(k):return sum(r[k] for r in items)
    def total(k1,k2):return sum(r[k1][k2] for r in items)
    def fps(k):
        return dict(used=total(k,'n'),enhanced=total(k,'enhanced'),
                    g=sum(r[k]['mean_db']*r[k]['n'] for r in items)/total(k,'n'),
                    p=float(-10*np.log10(total(k,'chosen_mse_sum')/total(k,'photon_mse_sum'))))
    ages=np.sort([np.inf if x is None else x for r in items for x in r['first_age_ms']])
    writes=[tick for r in items for tick in r['trace']]
    return dict(n=sumk('assigned'),first=fps('first'),last=fps('last'),last_timely=fps('last_timely'),
                primary_ontime=sumk('first_actual_ontime'),revisions=sumk('revised'),revisions_ontime=sumk('revised_actual_ontime'),
                phase_ceiling=sumk('possible_revisions_without_cost'),ready=sumk('ready_revisions'),late_only=sumk('later_ready_unapplied_ids'),
                first_age_p95_ms=float(ages[int(np.ceil(.95*len(ages)))-1]),tick_gain=float(np.mean([t[6] for t in writes])),
                tick_yaw=float(np.mean([t[4] for t in writes])),tick_photon_yaw=float(np.mean([t[5] for t in writes])),
                ticks=len(writes),all_writes=sumk('n_50hz_writes'),verified=sumk('selected_reproduced'),
                held_age_p95_ms=float(np.quantile([v[3] for v in writes],.95)),changed=sumk('changed_yaw_vs_same_ids'))
def get(m,p,r=None):
    return aggregate([v for v in rs if v['mode']==m and v['policy']==p and (r is None or v['route']==r)])
s={m:{p:get(m,p) for p in pols} for m in modes}
cases={r:{m:{p:get(m,p,r) for p in pols} for m in modes} for r in routes}
old=rd(ROOT/'paced-host/summary.json')['aggregate'];native=rd(ROOT/'summary.json')['aggregate']
def ceiling_old():
    out={}
    for m in modes:
        tot=eligible=ready=0
        for p in (ROOT/'paced-host/runs').glob('*/*/'+m+'/actor.json'):
            a=rd(p);sink=rd(p.parent/'sink.json');ep=a['epoch'];last=-1
            for tick,i,arm,_,_,_ in sink:
                now=a['scheduled_ticks_ns'][tick]
                if i<0 or i!=last:last=i;continue
                if arm or now>ep+round(((i+.5)/30+1/30)*1e9):continue
                if i<35 and now>=ep+round(((i+1+.5)/30+.010)*1e9):continue
                eligible+=1
                w=a['worker'][str(i)]
                if w.get('worker_done_ns',1e30)<=now and w.get('received_ns',1e30)<=now:ready+=1
        out[m]=dict(additional_time_slots=int(eligible),physical_result_read_by_scheduled_actor=int(ready))
    return out
prior=ceiling_old()
rng=np.random.default_rng(280308);idx=rng.integers(0,len(routes),(20000,len(routes)))
def contrast(m,a,b,fn):
    delta=np.array([fn(cases[r][m][a])-fn(cases[r][m][b]) for r in routes])
    return dict(mean=float(delta.mean()),lo=float(np.quantile(delta[idx].mean(axis=1),.025)),hi=float(np.quantile(delta[idx].mean(axis=1),.975)),cases=delta.tolist())
deltas={m:{'last_optical':contrast(m,'Revise','First',lambda v:v['last_timely']['g']),'tick_optical':contrast(m,'Revise','First',lambda v:v['tick_gain']),
           'tick_yaw':contrast(m,'Revise','First',lambda v:v['tick_yaw'])} for m in modes}
def form(x):return f"{x['mean']:+.5f} [{x['lo']:+.5f}, {x['hi']:+.5f}]"
v=s['Gyro']['Revise'];f=s['Gyro']['First'];b=s['RGB']['Revise']
l=['# Refinement of the same frame at a subsequent control tick','',
f"Permitting a second presentation of the same frame increased timely gyro-conditioned outputs from {f['last_timely']['enhanced']}/216 to {v['last_timely']['enhanced']}/216. Of these, {v['revisions']} were deliberate same-ID revisions. Initial commands continued to reach the OS sink by 33⅓ ms for {v['primary_ontime']}/216 assigned exposures. Mean image gain of the last timely version changed from {f['last_timely']['g']:+.4f} to {v['last_timely']['g']:+.4f} dB over the matched mandatory Photon. The paired all-tick gyro yaw error change versus the original policy was {deltas['Gyro']['tick_yaw']['mean']:+.5f} rad/s.",'',
'The matched host test ran First and Revise separately at every model/route combination in alternating order on the same six prerecorded RAW+IMU streams. Each exposure kept its first response. During a hold, the controller could install one ready result for the same ID until age 33⅓ ms and strictly before the next nominal RAW release. Both policies ran the same optional model on each available image. The same raw-input GPU-free pipeline, CPU allocation, actual binary read and write, 50 Hz actor and 30 Hz exposure clocks applied. A new input had priority at every check. The sink is an operating-system pipe in an open-loop replay. No 12D command was executed by this experiment.','',
line(['Mode','Policy','First on time / assigned','First enhanced','Revisions timely / sent','Last timely enhanced','p95 first center→sink ms','ΔPSNR first / last timely dB','All-write ΔPSNR dB','All-write yaw MAE rad/s']),line(['---']*10)]
for m in modes:
    for p in pols:
        x=s[m][p]
        l.append(line([m,p,f"{x['primary_ontime']}/{x['n']}",x['first']['enhanced'],f"{x['revisions_ontime']}/{x['revisions']}",x['last_timely']['enhanced'],f"{x['first_age_p95_ms']:.2f}",f"{x['first']['g']:+.4f} / {x['last_timely']['g']:+.4f}",f"{x['tick_gain']:+.4f}",f"{x['tick_yaw']:.5f}"]))
l+=['','All actually applied buffers were independently decoded against the frozen reference using the packets available to the consumer before the shutter closed. Repeated held commands also contribute to all-write optical gain and yaw error, including images carried past their 33⅓ ms fresh-response budget. The yaw oracle tracks the most recently closed frame at each scheduled consumer tick. First epochs are short and host scheduling can differ across paired starts.','',
line(['Mode','Policy','Extra phase-compatible IDs','Already read in time','Late ready IDs without newer RAW','Paired Photon yaw MAE on same used IDs','Last timely mean / pooled dB','Age p95 all writes incl. holds ms']),line(['---']*8)]
for m in modes:
    for p in pols:
        x=s[m][p]
        l.append(line([m,p,x['phase_ceiling'],x['ready'],x['late_only'],f"{x['tick_photon_yaw']:.5f}",f"{x['last_timely']['g']:+.4f} / {x['last_timely']['p']:+.4f}",f"{x['held_age_p95_ms']:.2f}"]))
l+=['','The phase ceiling counts distinct unenhanced IDs that could be reused on actual held ticks while still fresh before any newer exposure. Without execution cost or timing noise, nominal centers in each 100 ms cycle fall at 16⅔, 50 and 83⅓ ms. Their nominal earliest writes land around 40, 60 (when raw and actor coincide) and 100 ms. Only the middle phase can receive a second 50 Hz write by center+33⅓ ms, at 80 ms. If the first response itself waits until 80 ms, that opportunity vanishes. On the original independent two-repeat archives, the new phase restriction leaves %d RGB and %d gyro buffers physically ready by a scheduled held tick. Late-ready IDs were observed and never upgraded after the limit.'%(prior['RGB']['physical_result_read_by_scheduled_actor'],prior['Gyro']['physical_result_read_by_scheduled_actor']),'',
line(['Case','Gyro last timely First→Revise','Gyro revised (timely)','Last timely gyro ΔPSNR First→Revise dB','All-write gyro yaw MAE First→Revise rad/s','RGB last timely First→Revise']),line(['---']*6)]
for r in routes:
    rf,rv=cases[r]['Gyro']['First'],cases[r]['Gyro']['Revise'];af,av=cases[r]['RGB']['First'],cases[r]['RGB']['Revise']
    l.append(line([r,f"{rf['last_timely']['enhanced']} → {rv['last_timely']['enhanced']}",rv['revisions_ontime'],f"{rf['last_timely']['g']:+.4f} → {rv['last_timely']['g']:+.4f}",f"{rf['tick_yaw']:.5f} → {rv['tick_yaw']:.5f}",f"{af['last_timely']['enhanced']} → {av['last_timely']['enhanced']}"]))
l+=['','Difference Revise minus First, paired across six independent route/surface labels in this engineering sample. Percentile intervals resample the six cases 20,000 times. Cases share a synthetic visual task and repeated raw frames, limiting generalization.','',
line(['Mode','Last timely version ΔPSNR dB [95%]','All-write ΔPSNR dB [95%]','All-write yaw MAE Δ rad/s [95%]']),line(['---']*4)]
for m in modes:
    x=deltas[m];l.append(line([m,form(x['last_optical']),form(x['tick_optical']),form(x['tick_yaw'])]))
l+=['','[Preregistered design](PROTOCOL.md), [actual timestamps and source arrays](runs/), [audited data](summary.json), [verifier](score.py), [comparison across all timing experiments](../TIMING.md).']
(H/'README.md').write_text('\n'.join(l)+'\n')
(H/'summary.json').write_text(json.dumps(dict(aggregate=s,by_case=cases,paired_differences=deltas,prior_ceiling=prior),indent=1,allow_nan=False)+'\n')
t=['# From exposure to the action actually received','',
f"On the six preassigned 36-frame Go2 routes, offline gyro restoration improved the mean PSNR versus Photon by +0.175 to +0.280 dB per case. An unpaced native PhysX actor used one enhanced gyro frame in 216. A shared-clock open-loop replay used 22 in 432 under the original first-opportunity policy. A separately registered replay that allowed one same-ID revision before the 33⅓ ms deadline used {v['last_timely']['enhanced']} in 216, including {v['revisions_ontime']} timely second writes. This establishes a post-acquisition delivery improvement; it does not establish a robot steering benefit.",'',
line(['Stage','Destination/clock','Gyro frames on time','Gyro enhanced by deadline','Gyro ΔPSNR vs same RAW Photon, mean / pooled dB','Steering endpoint']),line(['---']*6),
line(['Native closed loop','12D PhysX write, simulated / wall clock','216/216 simulated, 0/216 actual','1/216 in sim, 0/216 on host',f"{native['Gyro']['g_frame']:+.4f} / {native['Gyro']['g_pooled']:+.4f}",'Pixel replacement affected one steering command']),
line(['Prerecorded First, 2 repeats','50 Hz OS pipe, host','432/432','22/432',f"{old['Gyro']['mean_gain_db']:+.4f} / {old['Gyro']['pooled_gain_db']:+.4f}",f"Tick yaw MAE {old['Gyro']['tick_target_mae']:.5f} rad/s"]),
line(['Matched First','50 Hz OS pipe, host',f"{f['primary_ontime']}/216",f"{f['last_timely']['enhanced']}/216",f"{f['last_timely']['g']:+.4f} / {f['last_timely']['p']:+.4f}",f"Tick yaw MAE {f['tick_yaw']:.5f} rad/s"]),
line(['Matched Revise','50 Hz OS pipe, host',f"{v['primary_ontime']}/216",f"{v['last_timely']['enhanced']}/216",f"{v['last_timely']['g']:+.4f} / {v['last_timely']['p']:+.4f}",f"Tick yaw MAE {v['tick_yaw']:.5f} rad/s"]),'',
f"The separate mandatory Photon path determined first-response reliability. Revisions recovered useful pixels without waiting for the optional worker on the first write. On all 50 Hz writes, including held previous images, mean optical gain in the matched gyro arm changed from {f['tick_gain']:+.4f} to {v['tick_gain']:+.4f} dB. The matched RGB-only revision arm achieved {b['last_timely']['g']:+.4f} dB by the same last-timely image definition. Held-frame age and angular-control error remain separate outcomes. The paired gyro change in steering error has mean and case-bootstrap interval {form(deltas['Gyro']['tick_yaw'])} rad/s, where smaller is better.",'',
f"Even First accepted 22/432 gyro outputs in the original replay and {f['first']['enhanced']}/216 in the new matched run. Host scheduling materially changes the absolute acceptance rate. Within the same Revise execution, the immutable first writes yielded {v['first']['g']:+.4f} dB and the final timely image yielded {v['last_timely']['g']:+.4f} dB, isolating an observed {v['last_timely']['g']-v['first']['g']:+.4f} dB from the additional same-ID writes without comparing host loads. There were {v['all_writes']} physical pipe writes in this arm. The {v['ticks']} writes with a closed camera frame define the yaw and carried-image metrics. The remaining writes occurred at startup before the first reference existed.",'',
'The native experiment includes CPU rendering of 48 exposure samples and actual 12D actor writes. The post-acquisition tests release already rendered frames at scheduled shutter close, use only delivered 200 Hz FLU gyro, and issue steering commands to a real host pipe. All experiments use linear RGB with the same 2500 white electrons at 20 ms, the same frozen student weights, and the primary three-core allocation. This evidence supports feasibility of timed post-acquisition image improvements in the measured host configuration. Physical camera transport, motor feedback and useful downstream action remain unestablished.','',
'[Native 12D evidence](README.md) · [Host-clock two-repeat study](paced-host/README.md) · [First versus same-ID revision](paced-refine/README.md).']
(ROOT/'TIMING.md').write_text('\n'.join(t)+'\n')
