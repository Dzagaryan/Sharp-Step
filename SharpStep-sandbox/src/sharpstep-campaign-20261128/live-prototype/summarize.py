"""Verify frame-to-action joins against the direct PhysX export and score every intended RGB."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"control_gs"))
from photon_restore import filter_rgb

def read(path):
    return json.loads(path.read_text())

def q(values,frac=.95):
    return float(np.quantile(values,frac)) if len(values) else None

def policy_quantile(values,frac=.95):
    x=np.sort(np.asarray(values))
    value=x[int(np.ceil(frac*len(x)))-1]
    return float(value) if np.isfinite(value) else None

def delay_ns(stop,start):
    return (stop-start)/1e6

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def psnr(rgb,ref):
    mse = np.square(rgb.astype('f4')-ref).reshape(len(ref),-1).mean(axis=1)
    return -10*np.log10(mse/255**2)

def summ(mode):
    dest = HERE/mode
    doc,obs=read(dest/'vision/controller.json'),read(dest/'vision/integration.json')
    phys=np.load(dest/'physics/trajectory.npz')
    actions={s['frame_id']:s for s in obs['actuations']}
    native={s['frame_id']:s for s in doc['applied']}
    dec=obs['decodes']
    rows=doc['rows']
    assert set(native)==set(actions)=={r['frame_id'] for r in rows if r['status']=='used'}
    assert [r['frame_id'] for r in rows]==[r['frame_id'] for r in dec]==list(range(36))
    with np.load(dest/'vision/frames.npz') as frames:
        image,raw,ref,box=(frames[k] for k in ['output','raw','target','box_center_x'])
    assert image.shape==raw.shape==ref.shape==(36,216,384,3)
    assert image.dtype==raw.dtype==ref.dtype==np.uint8
    base=np.stack([filter_rgb(x,1000,20) for x in raw])
    for i,d in enumerate(dec):
        if not d['active']:
            np.testing.assert_array_equal(image[i],base[i])
    narr,qarr,sarr,ds,dt=[],[],[],[],[]
    allhost,hostrgb,hostrender,trace=[],[],[],[]
    for i,(r,d) in enumerate(zip(rows,dec)):
        centerns,tick_s=obs['centers'][str(i)]
        rawns=obs['raw_ready'][str(i)]
        assert r['exposure_ms']==20 and abs(r['ready_s']-r['center_s']-.010)<1e-10
        assert r['cutoff_s']==r['ready_s'] and r['service_start_s']+1e-9>=r['ready_s']
        assert 0<=tick_s-r['center_s']+1e-9<=.005000001
        d_ms=delay_ns(d['stop_ns'],d['start_ns'])
        render_ms=delay_ns(rawns,centerns)
        assert render_ms>0 and r['measured_service_ms']>=d_ms
        ds.append(d_ms); sarr.append(r['measured_service_ms'])
        qarr.append((r['service_start_s']-r['ready_s'])*1000)
        dt.append((r['output_s']-r['center_s'])*1000)
        hostrender.append(render_ms)
        td=wh=None
        if i in actions:
            a=actions[i]
            t=a['application_s']
            assert t==r['used_s']==native[i]['t'] and t+1e-9>=r['output_s']
            indices=np.where(np.isclose(phys['joint_target_applied_s'],t,atol=1e-9,rtol=0))[0]
            assert len(indices)==1
            ix=indices[0]
            target=phys['joint_target_issued_rad'][0,ix]
            np.testing.assert_array_equal(target,np.array(a['target_rad'],dtype='f4'))
            np.testing.assert_array_equal(phys['body_command_m_s_rad_s'][0,ix],np.array(a['body'],dtype='f4'))
            assert digest(target)==a['target_sha256']
            assert digest(np.array(a['raw_actor'],dtype='f4'))==native[i]['action_sha256']==a['raw_sha256']
            td=(t-r['center_s'])*1000; wh=delay_ns(a['host_application_ns'],centerns)
            hostrgb.append(delay_ns(a['host_application_ns'],rawns))
        narr.append(np.inf if td is None else td)
        allhost.append(np.inf if wh is None else wh)
        trace.append(dict(i=i,use=r['status'],queue_ms=qarr[-1],service_ms=sarr[-1],decode_ms=ds[-1],
                          host_center_tick_to_rgb_ms=render_ms,host_center_tick_to_apply_ms=wh,
                          sim_center_to_apply_ms=td,sim_center_to_rgb_output_ms=dt[-1],active=d['active']))
    good=[v for v in narr if np.isfinite(v)];goodhost=[v for v in allhost if np.isfinite(v)]
    rawp,basep,p=psnr(raw,ref),psnr(base,ref),psnr(image,ref)
    vis=[i for i in range(len(rows)) if rows[i]['target_u_px'] is not None and np.isfinite(box[i])]
    act_ms=[d for d,r in zip(ds,dec) if r['active']]
    sat=sum(abs(a['yaw'])>=.69999 for a in native.values())
    num=len(narr);limit=1000/30+1e-8
    result=dict(frames=num,frame_shape=list(image.shape[1:]),applied=len(good),status=dict(Counter(x['status'] for x in rows)),
                cnn_fired=len(act_ms),cnn_history_valid=sum(r['history_valid'] is True for r in dec),target_pairs=len(vis),
                target_center_abs_error_px=q([abs(rows[i]['target_u_px']-box[i]) for i in vis],.5),
                yaw_saturated_applied=sat,decode_p50_ms=q(ds,.5),decode_p95_ms=q(ds),active_decode_p50_ms=q(act_ms,.5),
                active_decode_p95_ms=q(act_ms),service_p95_ms=q(sarr),service_p50_ms=q(sarr,.5),queue_to_start_p95_ms=q(qarr),
                sim_center_to_rgb_p95_ms=q(dt),sim_center_to_apply_all_p95_ms=policy_quantile(narr),
                sim_center_to_apply_used_p95_ms=policy_quantile(good) if good else None,
                sim_center_to_apply_used_p50_ms=policy_quantile(good,.5) if good else None,sim_ontime=sum(t<=limit for t in narr),
                host_center_tick_to_raw_p50_ms=q(hostrender,.5),host_center_tick_to_raw_p95_ms=q(hostrender),
                host_raw_to_apply_used_p95_ms=q(hostrgb),host_center_tick_to_apply_all_p95_ms=policy_quantile(allhost),
                host_center_tick_to_apply_used_p95_ms=policy_quantile(goodhost) if goodhost else None,host_ontime=sum(t<=limit for t in allhost),
                max_center_to_sample_skew_ms=1000*max(obs['centers'][str(i)][1]-rows[i]['center_s'] for i in range(len(rows))),
                mean_frame_psnr_db=dict(raw=float(rawp.mean()),photon=float(basep.mean()),applied_decoder=float(p.mean())),
                mean_gain_vs_own_photon_db=float((p-basep).mean()))
    (dest/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (dest/'timing.json').write_text(json.dumps(trace,indent=2,allow_nan=False)+'\n')
    return result

if __name__=='__main__':
    modes=sys.argv[1:] or ['Photon','C','S']
    stats={m:summ(m) for m in modes}
    out=json.dumps(stats,indent=2,allow_nan=False)+'\n'
    if len(modes)==3:
        (HERE/'summary.json').write_text(out)
    print(out)
