"""Verify selected color buffers, actual angular command, actual PhysX target, clocks and paired quality."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'live-prototype'
smod=importlib.util.spec_from_file_location('verify_native',PREV/'summarize.py')
s=importlib.util.module_from_spec(smod);smod.loader.exec_module(s)
from photon_restore import filter_rgb
from visual_servo import ServoVision
def hashed(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def close(a,b):return abs(a-b)<=1e-6
def yaw(u):return np.clip(-2.4*(u-250.)/276.,-.7,.7)
def phase(folder,mode):
    s.HERE=HERE/folder;core=s.summ(mode)
    dest=s.HERE/mode
    a=read(dest/'vision/arbitration.json');ct=read(dest/'vision/controller.json')
    physical={t['frame_id']:t for t in read(dest/'vision/integration.json')['actuations']}
    with np.load(dest/'vision/frames.npz') as z:
        raw,imgs,ref,boxes=[z[k] for k in ('raw','output','target','box_center_x')]
    photons=np.stack([filter_rgb(raw[i],1000,20) for i in range(len(raw))])
    selected=[];applied=[];yaw_changed=0;error_real=[];error_base=[];px_chosen=[];px_base=[];wait=[]
    ss=[];rre=[];worker_clock=[]
    for i,(r,v) in enumerate(zip(ct['rows'],a['frames'])):
        assert r['frame_id']==i==v['i']
        if v['selected']=='Photon':
            np.testing.assert_array_equal(imgs[i],photons[i])
        else:
            assert v['selected']=='Accelerated' and v['submit']=='submitted'
            assert hashed(imgs[i])==v['worker_rgb_sha256']
            assert v['worker_done_ns']<=v['received_ns']<=physical[i]['host_application_ns']
            assert v['optional_output_s']<=r['used_s']+1e-9 and abs(v['arbitrated_s']-r['used_s'])<1e-9
            selected.append(i)
        if 'worker_done_ns' in v:
            worker_clock.append((v['worker_done_ns']-v['worker_start_ns'])/1e6)
            wait.append((v['worker_done_ns']-v['foreground_start_ns'])/1e6)
        if r['status']=='used':
            applied.append(i)
            chosen_u=ServoVision.find_box(imgs[i]);base_u=ServoVision.find_box(photons[i])
            assert chosen_u is not None and close(chosen_u,r['target_u_px']) and close(yaw(chosen_u),r['yaw_command_rad_s'])
            assert abs(v['arbitrated_s']-r['used_s'])<1e-9
            oracle=yaw(boxes[i])
            yc=yaw(chosen_u);yb=yaw(base_u)
            yaw_changed+=abs(yb-yc)>1e-6
            error_real.append(abs(yc-oracle));error_base.append(abs(yb-oracle))
            px_chosen.append(abs(chosen_u-boxes[i]));px_base.append(abs(base_u-boxes[i]))
    pair=s.psnr(imgs,ref)-s.psnr(photons,ref)
    out=dict(mode=mode,applied=len(applied),within=core['sim_ontime'],all_application_p95_ms=core['sim_center_to_apply_all_p95_ms'],
       used_application_p95_ms=core['sim_center_to_apply_used_p95_ms'],host_within=core['host_ontime'],host_all_p95_ms=core['host_center_tick_to_apply_all_p95_ms'],
       foreground_p50_ms=core['service_p50_ms'],foreground_p95_ms=core['service_p95_ms'],model_queue_p95_ms=core['queue_to_start_p95_ms'],
       selected=len(selected),selected_ids=selected,applied_ids=applied,
       submissions=dict(Counter(x['submit'] for x in a['frames'])),choices=dict(Counter(str(x['selection_reason']) for x in a['frames'])),
       applied_choices=dict(Counter(a['frames'][i]['selected'] for i in applied)),statuses=core['status'],
       mean_gain_vs_paired_photon_all_db=float(pair.mean()),mean_gain_vs_paired_photon_applied_db=float(pair[applied].mean()) if applied else None,
       mean_gain_vs_paired_photon_selected_db=float(pair[selected].mean()) if selected else None,
       actual_change_in_yaw_vs_same_photon=int(yaw_changed),mean_abs_yaw_error_vs_known_rad_s=float(np.mean(error_real)),
       same_input_photon_mean_abs_yaw_error_vs_known_rad_s=float(np.mean(error_base)),mean_abs_target_px=float(np.mean(px_chosen)),
       same_photon_mean_abs_target_px=float(np.mean(px_base)),
       optional_worker_p50_ms=s.q(worker_clock,.5),optional_worker_p95_ms=s.q(worker_clock),optional_end_to_end_p95_ms=s.q(wait),startup=a['setup'])
    (dest/'phase-metrics.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    return out
if __name__=='__main__':
    for fd in sys.argv[1:]:
        result={m:phase(fd,m) for m in ['Photon','Always','Phase']}
        (HERE/fd/'phase-summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
