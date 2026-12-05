import json
from pathlib import Path
import numpy as np
from measure import HERE,read,dump,mean,mpsnr
routes=[s['clip_id'] for s in read(HERE/'design.json')['clips']]
modes=['Photon','RGB','Gyro']
tab=[];same=[]
def f(v,n=3):
    return '—' if v is None else f'{v:.{n}f}'
for r in routes:
    p=HERE/'runs'/r
    with np.load(p/'Photon/physics/trajectory.npz') as tr:b=tr['joint_target_issued_rad'][0]
    for m in modes:
        row=read(p/m/'compact-metrics.json');tim=read(p/m/'timing-diagnostic.json')
        with np.load(p/m/'physics/trajectory.npz') as tr:a=tr['joint_target_issued_rad'][0]
        z=np.max(np.abs(a-b),axis=1)
        row.update(timing=tim,joint_writes_vs_photon=len(z),changed_12d_writes_vs_photon=int((z>1e-6).sum()),
                   mean_absolute_joint_delta_vs_photon=float(abs(a-b).mean()),max_absolute_joint_delta_vs_photon=float(z.max()))
        tab.append(row)
    same.append(read(p/'Photon/identical-input.json'))
def fmtrow(cells):return '| '+' | '.join(map(str,cells))+' |'
cols=['Terrain/route','Policy','Applied / on-time sim','On-time host','Enhanced','ΔPSNR applied dB','Changed yaw vs paired Photon','Changed entire 12D writes vs Photon branch','Yaw MAE rad/s','Host p95 ms']
lines=['# Full-frame compact model inside native Go2 visual steering','',
'Across 648 assigned exposures and 18 separate live native runs, every image produced a verified 12D joint-target write by the 33⅓ ms simulated deadline. Zero writes met the same deadline on the actual host clock. The optional RGB student reached one of 216 writes and the gyro student one of 216. The mandatory Photon fallback covered the other 430 compact-arm opportunities. On this configuration the off-line image improvement scarcely reached control.','',fmtrow(cols),fmtrow(['---']*len(cols))]
for row in tab:
    lines.append(fmtrow([row['route'],row['mode'],f"{row['used']}/36 · {row['sim_ontime']}/36",f"{row['host_ontime']}/36",row['selected'],f(row['applied']['delta_mean_db'],4),row['changed_yaw_same_raw'],row['changed_12d_writes_vs_photon'],f(row['mean_yaw_error_rad_s'],5),f(row['host_recorded_p95_ms'],1)]))
lines+=['','Every simulated center-to-actual-12D p95 is 30.0 ms. The host column starts at the observed native callback at or after exposure center, giving the simulator the most favorable center timestamp. The adjacent host callbacks bound the unknown exact center between physical samples. Even the favorable bound yields zero on-time host writes. The render uses the standard 48 exposure samples, linear 384×216 global shutter, calibrated 2500 white electrons per 20 ms and 3 electrons read-noise RMS. All arms reserve host 2 and optional worker 4,6. Full raw/selected/sharp frames, all host timestamps, 401 native 200 Hz gyro packets and 101 joint-target writes per branch are retained. Every actual used 12D target was cross-checked byte-for-byte with the independent physical export, the sharp and pose streams were used solely to render or score.','', '## Where the image information was lost','','For each arm medians or ranges below are calculated on whole runs. Receipt was required at the earliest eligible 50 Hz actor opportunity. Native physics was unpaced. Rendering extended the wall-clock delay before the RAW became available, then the process traversed multiple simulated physics ticks faster than real time. The last two columns diagnose the wall/sim distinction by ignoring the actual actor receipt only in the final column.','',fmtrow(['Arm','Full-frame submitted / available','Applied optical gain mean / pooled dB','p50 raw callback to actual 12D, range ms','p50 worker inference+detector, range ms','Worker finished by actual 12D','Worker within simulated tick cost only']),fmtrow(['---']*7)]
agg={}
for mode in modes:
    rr=[r for r in tab if r['mode']==mode]
    rr0=[r['timing']['raw_foreground_to_actual_12D_p50_ms'] for r in rr]
    w=[r['worker_p50_ms'] for r in rr if r['worker_p50_ms'] is not None]
    g=sum(r['applied']['delta_mean_db']*r['used'] for r in rr)/sum(r['used'] for r in rr)
    ss=sum(r['applied']['chosen_sse'] for r in rr);bb=sum(r['applied']['photon_sse'] for r in rr)
    gp=float(-10*np.log10(ss/bb))
    stats=dict(assigned=sum(r['n'] for r in rr),applied=sum(r['used'] for r in rr),selected=sum(r['selected'] for r in rr),host_ontime=sum(r['host_ontime'] for r in rr),
               sim_ontime=sum(r['sim_ontime'] for r in rr),g_frame=g,g_pooled=gp,strict_host=sum(r['host_absolute_possible'] for r in rr),
               finished_before_actual_joint_write=sum(r['timing']['worker_done_before_actual_12D'] for r in rr),
               model_cost_only_within=sum(r['timing']['end_if_receipt_disregarded'] for r in rr))
    agg[mode]=stats
    sub=sum(r['submissions'].get('submitted',0) for r in rr)
    lines.append(fmtrow([mode,f"{sub} / {stats['selected']}",f'{g:+.4f} / {gp:+.4f}',f'{min(rr0):.1f}–{max(rr0):.1f}',f'{min(w):.1f}–{max(w):.1f}' if w else '—',stats['finished_before_actual_joint_write'],stats['model_cost_only_within']]))
lines+=['','Every applied fallback contributes exactly zero in the optical columns. Changes to 12D targets compare entire branches on the same seeded native case, allowing later feedback divergence. The selected output replaced the measured color pixels on two opportunities. A replacement may leave the steering command identical when the target centroid barely moves or yaw saturates. No operational steering gain is demonstrated.','', '## Identical-input counterfactual','','Applying both frozen students after the fact to every RAW and causal IMU prefix from each Photon branch bounds what consistent availability could recover. This table describes optical opportunity on exactly the same images. No offline candidate is added to native applied counts.','',fmtrow(['Case','RGB vs Photon mean / pooled dB','Gyro vs Photon mean / pooled dB','Gyro vs RGB mean / pooled dB','Yaw MAE Photon / RGB / gyro rad/s']),fmtrow(['---']*5)]
for item in same:
    d=item['frozen_modes'];a=d['rgb'];g=d['candidate'];b=d['photon']
    lines.append(fmtrow([item['route'],f"{a['mean_gain_db']:+.3f} / {a['pooled_gain_db']:+.3f}",f"{g['mean_gain_db']:+.3f} / {g['pooled_gain_db']:+.3f}",f"{g['mean_gain_db']-a['mean_gain_db']:+.3f} / {g['pooled_gain_db']-a['pooled_gain_db']:+.3f}",' / '.join(f"{k['potential_mean_yaw_abs_error_rad_s']:.4f}" for k in (b,a,g))]))
lines+=['','The three route-A cases revisit previously studied live terrain and visual scene seeds. The three preassigned route-B cases use new scene/dynamics seeds and changed commanded forward and lateral velocities. The rendered room has a planar visual floor even when the native robot walks on a wavy or uneven physical terrain. Each case is only 1.2 s of camera data. Treatment identity includes the optional compute load. More useful next evidence comes from post-acquisition camera I/O running on a shared clock or from a faster physical camera source than this inline renderer.','',
'The synthetic equivalence check matched 36/36 full guide fields and 72/72 full restored arrays byte-for-byte with the frozen scorer. It measured p50 RGB/gyro core inference of 8.15/8.19 ms; native production timings above include transfer and detection where labelled. Per-run resource records separate foreground CPU time, whole-process high-water RSS and child CPU. Whole-process peak includes Isaac startup and child creation and should not be assigned to student weights alone.','',
'Files: [protocol](PROTOCOL.md), [input design](design.json), [precommitted order](order.tsv), [equivalence](validation.json), [individual native runs](runs/), [paired details and resource](summary.json), [native producer](live.py), [worker](worker.py), [action verification](measure.py), [identical-input audit](identical.py), [independent shared-clock replay](paced-host/).']
(HERE/'README.md').write_text('\n'.join(lines)+'\n');dump(HERE/'summary.json',dict(aggregate=agg,cases=tab,identical=same))
