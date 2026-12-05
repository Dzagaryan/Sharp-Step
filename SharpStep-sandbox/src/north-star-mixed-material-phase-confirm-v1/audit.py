"""Reconstruct sampled images, applied commands, and arrival times from the executed trajectories."""
import json,sys
from pathlib import Path
import hashlib
import cv2,numpy as np
from scipy.spatial.transform import Rotation,Slerp
from camera import ROOT,RUNS,History,marker,probability,choose,observe
from event_override import EventOverride,detect_event
from mixed import Detector as MixedDetector
from world import geometry,make_view,render
sys.path.insert(0,str(RUNS/'north-star-photometric-gain-dev-v1'))
from gain import sensor_counts
from photon_restore import filter_rgb
D=json.loads((ROOT/'design.json').read_text());cv2.setNumThreads(1)
def read(path):return json.loads(path.read_text())
def data(path):
    with np.load(path) as z:return {k:z[k] for k in z}
def p95(a):return float(np.quantile(a,.95,method='higher'))
def verify(cohort,rid,kind,arm):
    path=ROOT/cohort/f'{rid}-{kind}-{arm}'
    spec=next(r for r in D['clips'] if r['clip_id']==rid);v=read(path/'events.json')
    frames=v['frames'];acts=v['acts'];tgt=data(path/'physical-target.npz')
    pre=data(path/'pre-roll.npz');material=read(path/'material-witness.json');assert material['after_rgb']==D['materials'][kind] and material['before_rgb']==D['materials']['before'] and abs(material['native_s']-spec['cue_s'])<1e-9
    phase=D['phases_s'][arm[-1]];samples=data(path/'physics/trajectory.npz');actors=data(path/'actors.npz');clock=data(path/'wall-clock.npz')
    t=samples['time_s'];host=clock['host_s'];epoch=float(clock['epoch'])
    np.testing.assert_allclose(t,np.arange(497)/200,rtol=0,atol=1e-12)
    full_t=np.r_[pre['time_s'],t];np.testing.assert_array_equal(clock['time_s'],full_t);np.testing.assert_array_equal(tgt['time_s'],full_t)
    assert pre['time_s'].tolist()==[-.005] and host[round(material['native_s']*200)+1]<=material['host_s']<host[round(material['native_s']*200)+2]
    np.testing.assert_array_equal(samples['joint_target_issued_rad'][0,1:],actors['joint_target'])
    np.testing.assert_array_equal(samples['body_command_m_s_rad_s'][0,1:],actors['body_request'])
    np.testing.assert_array_equal(samples['joint_target_issued_s'],samples['joint_target_applied_s'])
    assert len(acts)==124 and actors['raw_actor'].shape==(124,12)
    rays=read(path/'target-witness.json')
    assert all(hit['hit'] and 'moving_target' in hit['path'] and abs(hit['expected_m']-hit['distance'])<.001 for x in rays['rays'] for hit in x['hits'])
    assert np.max(abs(tgt['commanded_xyz']-tgt['measured_xyz']))<1e-5
    vis=data(path/'vision/frames.npz');motor=data(path/'vision/motor-rgb.npz')
    ids=motor['frame_id'].tolist();assert ids==[a['selected'] for a in acts if a['selected'] is not None]
    sel={a['selected']:a for a in acts if a['selected'] is not None}
    np.testing.assert_array_equal(vis['enhanced'][ids],motor['rgb'])
    counts=np.zeros(72,int)
    for g in v['groups']:
        i=g['i'];lo=g['first'];n=g['n'];assert lo==counts[i];ts=vis['subframe_s'][i,lo:lo+n]
        assert ts[0]==g['first_s'] and ts[-1]==g['last_s'] and ts[-1]<=g['native_s']+1e-10
        counts[i]+=n
    assert np.all(counts==24)
    trained=read(RUNS/'north-star-observed-light-pre-v1/model.json');model=None if arm=='base8' else data(RUNS/('north-star-moving-target-anticipation-dev-v1/weights-'+('C' if arm.startswith('C') else 'S')+'.npz'))
    mixed=MixedDetector(read(RUNS/'north-star-mixed-material-rgb-dev-v1/calibration.json')['thresholds']) if arm=='M0' else None
    override=EventOverride();hist=History(commands=arm.startswith('C'));last=-1000;ordinary=0.;triggers=[]
    for j,tt in enumerate(t):
        imu=samples['imu'][0,j];q=samples['joints'][0,j];feet=samples['contacts_n'][0,j];hist.telemetry(tt,imu[:3],imu[3:],q[:12],q[12:],feet)
        if j%4 or j//4>=124:continue
        k=j//4;a=acts[k];idx=a['selected'];assert a['tick']==k and a['poll_host']<=a['issued_host']<=a['applied_host']
        assert all(frames[f]['ready_host']<=a['poll_host']+.0001 for f in a['released'])
        assert idx==(max(a['released']) if a['released'] else None)
        trigger=False;risk=None
        if idx is not None:
            m=marker(vis['enhanced'][idx]);assert a['marker']==(list(m) if m else None)
            if m:ordinary=float(np.clip(-2.4*((m[0]-D['cx_px'])/D['wide_fx_px']-D['angular_reference_tangent']),-.7,.7))
            if model is not None:
                group=hist.features(k/50,m)
                if group is not None:
                    feature=group[int(arm.startswith('C'))];np.testing.assert_allclose(feature,a['features'],rtol=1e-5,atol=2e-5)
                    risk=probability(model,feature);assert abs(risk-a['risk'])<1e-5
                    if risk>=.5 and k>=last+30:last=k;trigger=True;triggers.append(idx)
        assert trigger==a['trigger'] and (risk is None)==(a['risk'] is None)
        active=k<last+15;assert active==a['active']
        y=.25*ordinary-.525 if active else ordinary
        assert abs(y-a['base_yaw'])<1e-7
        sig=None if idx is None else mixed.read(idx,vis['enhanced'][idx])['sign'] if mixed is not None else detect_event(vis['enhanced'][idx])
        assert sig==a['signal_sign']
        y,active=override.step(k,idx,sig,y);assert a['signal_active']==active and abs(y-actors['body_request'][k,2])<1e-7
        hist.issued(tt,actors['body_request'][k],actors['joint_target'][k])
    met=[];pos=np.vstack([pre['camera_position_m'],samples['camera_position_m'][0]]);quat=np.vstack([pre['camera_orientation_wxyz'],samples['camera_orientation_wxyz'][0]]);rot=Slerp(full_t,Rotation.from_quat(quat[:,[1,2,3,0]]));xyz=tgt['measured_xyz'];view=make_view(D,spec['scene_seed']);view.lens[:2]=D['wide_fx_px']
    interp=lambda ts,v:np.column_stack([np.interp(ts,full_t,col) for col in v.T])
    adc=np.load(path/'vision/adc14.npy',mmap_mode='r')
    for i,f in enumerate(frames):
        ref=(i+.5)/30;c=ref+phase;ms=f['exposure_ms'];times=vis['subframe_s'][i];np.testing.assert_allclose(times,c+((np.arange(24)+.5)/24-.5)*ms/1000,atol=1e-10,rtol=0)
        assert abs(f['lock_s']-np.floor((c-.020)*200+1e-8)/200)<1e-10 and f['choose_host']<np.interp(c-ms/2000,full_t,host)
        source=f['source'];prev=sel.get(i-2)
        if arm.startswith('L'):
            eligible=prev is not None and prev['sim']<=f['lock_s']+1e-9 and prev['applied_host']<=f['choose_host']
            assert eligible==(source is not None)
            if eligible:assert source['source']==i-2 and source['available_host']<=f['choose_host']
            desired=choose(trained['L'][np.searchsorted(trained['edges'],frames[i-2]['log_estimate'])]) if eligible else 20
        else:assert source is None;desired=8
        assert ms==desired
        levels=np.where(times<spec['switch_s'],spec['before'],spec['after'])
        np.testing.assert_array_equal(levels,f['levels'])
        acc=np.zeros((216,384,3),'f8')
        for p,r,x,lv,tt in zip(interp(times,pos),rot(times).as_matrix(),interp(times,xyz),levels,times,strict=True):
            view.atlas[2]=material['after_rgb'] if tt>=material['native_s']-1e-12 else material['before_rgb']
            geometry(D,view,x);view.paint(p,r);acc+=view.linear.astype('f8')*(float(lv)/levels[0])
        if min(levels)!=max(levels):acc/=sum(levels)/(24*levels[0])
        acc/=24;assert hashlib.sha256(acc).hexdigest()==f['linear_sha'],(rid,arm,i,'radiance')
        shot,noise,dose=sensor_counts(acc,spec['scene_seed'],i,ms,levels)
        codes=np.rint(np.clip(np.minimum(shot,16383)+noise,0,16383)).astype('u2')
        np.testing.assert_array_equal(codes,adc[i]);white=int(np.clip(np.rint(np.quantile(codes[:,:,1],.9)*255/180),32,16383));assert white==f['white']
        raw=np.rint(np.minimum(255.*codes.astype('f8')/white,255)).astype('u1');np.testing.assert_array_equal(raw,vis['raw'][i])
        z,_=observe(raw,ms);assert abs(z-f['log_estimate'])<1e-9
        rgb=filter_rgb(raw,white*8/ms,ms);np.testing.assert_array_equal(rgb,vis['enhanced'][i])
        view.atlas[2]=material['after_rgb'] if c>=material['native_s']-1e-12 else material['before_rgb'];geometry(D,view,interp([c],xyz)[0]);view.paint(interp([c],pos)[0],rot([c]).as_matrix()[0]);gt=render.to_uint8(view.linear)
        pix=np.where(view.ids==3)[1];area=len(pix);u=marker(rgb);correct=bool(area>=25 and u is not None and abs(u[0]-pix.mean())<=16 and i in sel)
        truth_own=gt;own_correct=correct
        view.atlas[2]=material['after_rgb'] if ref>=material['native_s']-1e-12 else material['before_rgb']
        geometry(D,view,interp([ref],xyz)[0]);view.paint(interp([ref],pos)[0],rot([ref]).as_matrix()[0]);gt=render.to_uint8(view.linear)
        pix=np.where(view.ids==3)[1];area=len(pix);correct=bool(area>=25 and u is not None and abs(u[0]-pix.mean())<=16 and i in sel)
        h=np.interp(c,full_t,host);hc=np.interp(c+ms/2000,full_t,host);ack=sel[i]['applied_host'] if i in sel else None
        ps=lambda w:float(-10*np.log10(np.square(w.astype('f8')/255).mean()))
        err=rgb.astype('i2')-gt.astype('i2')
        if i in sel:assert sel[i]['sim']>=ref-1e-10 and sel[i]['poll_host']>=epoch+ref
        oe=rgb.astype('i2')-truth_own.astype('i2')
        met.append(dict(i=i,center=c,common_center=ref,observed_common_ms=None if ack is None else 1000*(ack-np.interp(ref,full_t,host)),own_correct=own_correct,
                        own_full=ps(oe),own_crop=ps(oe[8:-8,8:-8]),new_material_samples=int(np.sum(times>=material['native_s']-1e-12)) if kind!='none' else 0,observed_host=h,shutter=ms,full=ps(err),crop=ps(err[8:-8,8:-8]),visible=area>=25,correct=correct,
                        common_ms=None if ack is None else 1000*(ack-(ref+epoch)),observed_ms=None if ack is None else 1000*(ack-h),
                        observed_close_to_publication_ms=1000*(f['ready_host']-hc),post_ms=1000*(f['filter_host']-f['post_started'])))
    debt=(host-epoch-full_t)*1000;primary=met[:60];cent=np.array([m['observed_host'] for m in met])
    p=lambda k:p95([np.inf if m[k] is None else m[k] for m in primary])
    debt95=p95(debt);end=debt[-1];rtf=(full_t[-1]-full_t[0])/(host[-1]-host[0]);fps=(len(cent)-1)/(cent[-1]-cent[0]);period=p95(np.diff(cent)*1000)
    health=bool(debt95<=10 and end<=20 and rtf>=.98 and fps>=29.4 and period<=45 and sum(m['observed_ms'] is not None for m in primary)>=57)
    signal_idx=override.frame_id;sig_act=None if override.start_tick is None else acts[override.start_tick]
    return dict(rid=rid,kind=kind,arm=arm,phase=phase,common_observed_p95=p('observed_common_ms'),correct_before=sum(m['correct'] for m in primary if m['common_center']<material['native_s']-1e-12),
                n_before=sum(m['common_center']<material['native_s']-1e-12 for m in primary),signal_source_frame=signal_idx,signal_output=override.sign,
                signal_source_new_samples=None if signal_idx is None else met[signal_idx]['new_material_samples'],
                event_motor_native_s=None if sig_act is None else sig_act['sim'],event_to_motor_ms=None if sig_act is None else 1000*(sig_act['applied_host']-material['host_s']),
                negative_correct=kind=='none' and sig_act is None,event_correct=bool(sig_act and override.sign==kind and met[signal_idx]['new_material_samples']>0),rtf=rtf,fps=fps,p95_period=period,p95_debt=debt95,end_debt=end,receipts=len(sel),primary_receipts=sum(m['observed_ms'] is not None for m in primary),
                primary_correct=sum(m['correct'] for m in primary),primary_visible=sum(m['visible'] for m in primary),on_time=sum(m['observed_ms'] is not None and m['observed_ms']<=1000/30 for m in primary),
                common_p95=p('common_ms'),observed_p95=p('observed_ms'),close_pub_p95=p('observed_close_to_publication_ms'),post_p95=p('post_ms'),triggers=triggers,qualified=health,
                primary_psnr=np.mean([m['full'] for m in primary]),primary_crop=np.mean([m['crop'] for m in primary]),frames=met)
if __name__=='__main__':
    co,rid,kind,arm=sys.argv[1:];result=verify(co,rid,kind,arm);folder=ROOT/(co+'-scores');folder.mkdir(exist_ok=True);(folder/(rid+'-'+kind+'-'+arm+'.json')).write_text(json.dumps(result,sort_keys=True,default=lambda x:x.item())+'\n')
    print({k:v for k,v in result.items() if k!='frames'},flush=True)
