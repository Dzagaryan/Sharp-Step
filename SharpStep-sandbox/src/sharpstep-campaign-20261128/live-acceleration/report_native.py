"""Generate the cross-round native timing table without selecting runs."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def fmt(x):
    return '∞' if x is None else f'{x:.1f}'
def make():
    rows=['| Window | Method | CPU service p50 / p95 (ms) | Queue p95 (ms) | Sim all p95 (ms) | Applied / 36 | Within 33⅓ ms / 36 | Host all p95 (ms) |',
    '|---|---|---:|---:|---:|---:|---:|---:|'];details=[]
    for window in ('initial','reverse','prepared'):
        p=HERE/window/'summary.json'
        if not p.is_file():continue
        methods=json.loads(p.read_text())
        for m in ('Photon','C','Accelerated'):
            r=methods[m]
            rows.append(f"| {window} | {m} | {fmt(r['service_p50_ms'])} / {fmt(r['service_p95_ms'])} | {fmt(r['queue_to_start_p95_ms'])} | {fmt(r['sim_center_to_apply_all_p95_ms'])} | {r['applied']} | {r['sim_ontime']} | {fmt(r['host_center_tick_to_apply_all_p95_ms'])} |")
            integ=json.loads((HERE/window/m/'vision/integration.json').read_text())
            controller=json.loads((HERE/window/m/'vision/controller.json').read_text())
            slow=[dict(i=rr['frame_id'],ms=round(rr['measured_service_ms'],2)) for rr in controller['rows'] if rr['measured_service_ms']>100]
            details.append(dict(window=window,method=m,service_gt100ms=slow,host_within_deadline=r['host_ontime'],status=r['status'],
                host_used_p95_ms=r['host_center_tick_to_apply_used_p95_ms'],sim_used_p95_ms=r['sim_center_to_apply_used_p95_ms'],
                cnn_frames=r['cnn_fired'],gain_own_photon=r['mean_gain_vs_own_photon_db'],yaw_saturation=r['yaw_saturated_applied'],
                warm=json.loads((HERE/window/m/'vision/warm.json').read_text()) if window=='prepared' else None))
    (HERE/'native-table.md').write_text('\n'.join(rows)+'\n')
    (HERE/'native-details.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':make()
