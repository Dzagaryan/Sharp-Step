"""Per assigned RGB: physical optical center, exact actuator tick and verified joint target."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent
D=json.loads((H/'design.json').read_text())
keys=['A','B-mid','V-mid']
def read(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n')
def q95(values):
    vals=sorted(x if x is not None else float('inf') for x in values)
    if not vals:return None
    v=vals[int(np.ceil(.95*len(vals)))-1];return v if np.isfinite(v) else None
def sha(v):return hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
def receipt(spec,arm):
    rid=spec['clip_id'];case=H/'cases'/f'{rid}-{arm}'
    e=read(case/'events.json');acts=e['acts'];fs=e['frames'];per={}
    with np.load(case/'wall-clock.npz') as w:epoch=float(w['epoch']);p=w['time_s'];hs=w['host_s']
    with np.load(case/'actors.npz') as a:t=a['time_s'];joints=a['joint_target'];raw_u=a['raw_actor'];cmd=a['body_request']
    with np.load(case/'physics/trajectory.npz') as z:
        ts=z['time_s'];q=z['camera_orientation_wxyz'][0][:,[1,2,3,0]];xyz=z['camera_position_m'][0]
        np.testing.assert_allclose(t,z['joint_target_applied_s'][1:],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(joints,z['joint_target_issued_rad'][0,1:]);np.testing.assert_array_equal(z['joint_target_rad'][0,np.searchsorted(ts,t+.005-1e-9)],joints)
        np.testing.assert_array_equal(cmd,z['body_command_m_s_rad_s'][0,1:])
    with np.load(case/'vision/frames.npz') as z:cs=z['centers_s'];ms=z['ms'];enh=z['enhanced']
    np.testing.assert_allclose(cs,(np.arange(72)+.5)/30+spec['camera_phase_ms']*.001,rtol=0,atol=1e-12)
    assert np.isin(ms,[4,8,12,16]).all()
    np.testing.assert_allclose(p,np.arange(len(p))/200,rtol=0,atol=1e-9)
    np.testing.assert_allclose(t,np.arange(len(t))/50,rtol=0,atol=1e-9)
    with np.load(case/'vision/motor-rgb.npz') as z:ids=z['frame_id'];rgb=z['rgb']
    selected={x['selected']:x for x in acts if x['selected'] is not None}
    assert len(selected)==len(ids)==len(set(ids))
    for i,arr in zip(ids,rgb):np.testing.assert_array_equal(arr,enh[i])
    red={c:0 for c in ('eligible','fresh_at_raw','fresh_at_cut','timeout')};polled=np.array([x['poll_host'] for x in acts]);assigned=D['primary_frame_ids']
    for i in assigned:
        x=fs[i];a=selected.get(i);center=cs[i];c=epoch+center
        assert x['exposure_ms']==ms[i] and abs(x['center_s']-center)<1e-12
        assert all(v[1]<=x['post_cut_host']-epoch+1e-8 for v in x['post_packets'].values())
        if arm.startswith('A'):assert not set(x['post_packets']).intersection(['imu','enc','contact'])
        else:
            obs=[x['post_packets'][k] for k in ('imu','enc','contact') if k in x['post_packets']]
            for key in ('imu','enc','contact'):
                if key not in x['post_packets']:continue
                native,available=x['post_packets'][key];rate=20 if key=='enc' else 10
                assert abs(native*rate-.5-round(native*rate-.5))<1e-8 and available>=native+.020-1.e-9
            complete=len(obs)==3 and all(native>=x['last_row_end_s']-1.e-9 for native,host in obs)
            red['eligible']+=1;red['fresh_at_cut']+=int(complete);red['fresh_at_raw']+=int(complete and all(host<=x['raw_host']-epoch+1e-9 for native,host in obs));red['timeout']+=int(x['timeout'])
        first=int(np.searchsorted(polled,x['ready_host']))
        k=a['tick'] if a else None
        if a:
            assert k<len(t) and abs(t[k]-a['sim'])<1.e-10 and abs(t[k]-.02*k)<1.e-9
        per[i]=dict(id=i,center_s=float(center),first_row_s=x['first_row_start_s'],last_row_s=x['last_row_end_s'],raw_ms=(x['raw_host']-c)*1000,
            sensor_wait_ms=(x['post_cut_host']-x['raw_host'])*1000,ready_ms=(x['ready_host']-c)*1000,
            poll_tick_at_ready=first if first<len(t) else None,consumed_tick=k,applied_ms=(a['applied_host']-c)*1000 if a else None,marker=bool(a and a['marker'] is not None),
            base_tick=int(np.ceil(center*50-1e-9)),rgb_sha=sha(enh[i]),target_sha=sha(joints[k]) if a else None,actor_sha=sha(raw_u[k]) if a else None,
            physical_applied_s=float(t[k]) if a else None)
    centerwall=np.interp(cs,p,hs);debt=(hs-epoch-p)*1000
    selected_n=sum(v['consumed_tick'] is not None for v in per.values())
    rtf=(p[-1]-p[0])/(hs[-1]-hs[0]);fps=71/(centerwall[-1]-centerwall[0]);last=float(debt[-1]);debt95=q95(debt);period=q95(1000*np.diff(centerwall))
    tilt=Rotation.from_quat(q).as_matrix();base=xyz-np.einsum('nij,j->ni',tilt,np.array(D['camera_offset_m']));angle=np.rad2deg(np.arccos(tilt[:,2,2].clip(-1,1)))
    use=(ts>=cs[assigned[0]]-1/60-1e-9)&(ts<=cs[assigned[-1]]+1/60+1e-9)
    low=float(base[use,2].min());max_tilt=float(angle[use].max());resets=read(case/'physics/metadata.json')['reset_environments']
    def per95(k):return q95([v[k] for v in per.values()])
    return dict(route=rid,start=spec['paired_start'],phase_ms=spec['camera_phase_ms'],arm=arm,assigned=len(assigned),selected=selected_n,markers=sum(v['marker'] for v in per.values()),p95={k:per95(k) for k in ('raw_ms','sensor_wait_ms','ready_ms','applied_ms')},sensor=red,
        engineering=bool(rtf>=.98 and fps>=29.4 and debt95<=10 and last<=20 and period<=45 and selected_n>=57),rtf=rtf,fps=fps,debt95=debt95,terminal_debt=last,period95=period,
        min_height=low,max_tilt=max_tilt,stability=low>=.2 and max_tilt<=50,resets=resets,frames=per)
