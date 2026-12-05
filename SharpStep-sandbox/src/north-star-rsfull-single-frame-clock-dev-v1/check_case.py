"""Reconstruct sampled images, applied commands, and arrival times from the executed trajectories."""
import json,sys
from pathlib import Path
import hashlib
import cv2,numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent
sys.path.insert(0,str(RUNS/'north-star-wide-adc-servo-integration-dev-v1'))
from camera import marker,probability,observe
from common_clock import schedule
from check_ingress import verify as verify_policy
from world import geometry,make_view,render
sys.path.insert(0,str(RUNS/'north-star-photometric-gain-dev-v1'))
from gain import sensor_counts
from photon_restore import filter_rgb
D=json.loads((ROOT/'design.json').read_text());cv2.setNumThreads(1)
def read(path):return json.loads(path.read_text())
def data(path):
    with np.load(path) as z:return {k:z[k] for k in z}
def p95(a):return float(np.quantile(a,.95,method='higher'))
def verify(cohort,rid,arm):
    path=ROOT/cohort/f'{rid}-{arm}'
    spec=next(r for r in D['clips'] if r['clip_id']==rid);v=read(path/'events.json')
    frames=v['frames'];acts=v['acts'];tgt=data(path/'physical-target.npz')
    samples=data(path/'physics/trajectory.npz');actors=data(path/'actors.npz');clock=data(path/'wall-clock.npz')
    t=samples['time_s'];host=clock['host_s'];epoch=float(clock['epoch'])
    np.testing.assert_allclose(t,np.arange(497)/200,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(clock['time_s'],t);np.testing.assert_array_equal(tgt['time_s'],t)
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
    suppress_from=None
    if arm!='anchor':
        sch,p,k0=schedule(rid,arm,D)
        assert all(sch[a['tick']]==a['released'] for a in acts)
        suppress_from=k0 if arm=='pc' else None
    triggers,decision_ms=verify_policy(path,samples,actors,acts,vis,frames,'RSfull',D,marker,probability,read(RUNS/'north-star-full-proprioception-forecast-dev-v1/models.json'),suppress_from)
    met=[];pos=samples['camera_position_m'][0];quat=samples['camera_orientation_wxyz'][0];rot=Slerp(t,Rotation.from_quat(quat[:,[1,2,3,0]]));xyz=tgt['measured_xyz'];view=make_view(D,spec['scene_seed']);view.lens[:2]=D['wide_fx_px']
    interp=lambda ts,v:np.column_stack([np.interp(ts,t,col) for col in v.T])
    adc=np.load(path/'vision/adc14.npy',mmap_mode='r')
    for i,f in enumerate(frames):
        c=(i+.5)/30;ms=f['exposure_ms'];times=vis['subframe_s'][i];np.testing.assert_allclose(times,c+((np.arange(24)+.5)/24-.5)*ms/1000,atol=1e-10,rtol=0)
        assert abs(f['lock_s']-np.floor((c-.020)*200+1e-8)/200)<1e-10 and f['choose_host']<np.interp(c-ms/2000,t,host)
        assert f['source'] is None and ms==8
        levels=np.where(times<spec['switch_s'],spec['before'],spec['after'])
        np.testing.assert_array_equal(levels,f['levels'])
        acc=np.zeros((216,384,3),'f8')
        for p,r,x,lv in zip(interp(times,pos),rot(times).as_matrix(),interp(times,xyz),levels,strict=True):
            geometry(D,view,x);view.paint(p,r);acc+=view.linear.astype('f8')*(float(lv)/levels[0])
        if min(levels)!=max(levels):acc/=sum(levels)/(24*levels[0])
        acc/=24;assert hashlib.sha256(acc).hexdigest()==f['linear_sha'],(rid,arm,i,'radiance')
        shot,noise,dose=sensor_counts(acc,spec['scene_seed'],i,ms,levels)
        codes=np.rint(np.clip(np.minimum(shot,16383)+noise,0,16383)).astype('u2')
        np.testing.assert_array_equal(codes,adc[i]);white=int(np.clip(np.rint(np.quantile(codes[:,:,1],.9)*255/180),32,16383));assert white==f['white']
        raw=np.rint(np.minimum(255.*codes.astype('f8')/white,255)).astype('u1');np.testing.assert_array_equal(raw,vis['raw'][i])
        z,_=observe(raw,ms);assert abs(z-f['log_estimate'])<1e-9
        rgb=filter_rgb(raw,white*8/ms,ms);np.testing.assert_array_equal(rgb,vis['enhanced'][i])
        geometry(D,view,interp([c],xyz)[0]);view.paint(interp([c],pos)[0],rot([c]).as_matrix()[0]);gt=render.to_uint8(view.linear)
        pix=np.where(view.ids==3)[1];area=len(pix);u=marker(rgb);correct=bool(area>=25 and u is not None and abs(u[0]-pix.mean())<=16 and i in sel)
        h=np.interp(c,t,host);hc=np.interp(c+ms/2000,t,host);ack=sel[i]['applied_host'] if i in sel else None
        ps=lambda w:float(-10*np.log10(np.square(w.astype('f8')/255).mean()))
        err=rgb.astype('i2')-gt.astype('i2')
        use_area=0;use_error=None;use_aim=None;at_tick=None
        if i in sel:
            at_tick=sel[i]['tick'];moment=sel[i]['sim']
            geometry(D,view,interp([moment],xyz)[0]);view.paint(interp([moment],pos)[0],rot([moment]).as_matrix()[0])
            pixuse=np.where(view.ids==3)[1];use_area=len(pixuse)
            if use_area>=25:
                center_use=float(pixuse.mean());use_aim=float(abs(np.degrees(np.arctan((center_use-191.5)/220.8)-np.arctan(D['angular_reference_tangent']))))
                if u is not None:use_error=float(abs(u[0]-center_use))
        met.append(dict(i=i,motor_tick=at_tick,truth_x=float(pix.mean()) if area else None,truth_area=area,detected_x=u[0] if u else None,at_use_area=use_area,at_use_error_px=use_error,at_use_aim_deg=use_aim,at_use_correct=bool(use_error is not None and use_error<=16),at_use_correct_timely=bool(use_error is not None and use_error<=16 and (ack-(epoch+c))<=1/30+1.e-12),center=c,observed_host=h,shutter=ms,full=ps(err),crop=ps(err[8:-8,8:-8]),visible=area>=25,correct=correct,
                        common_ms=None if ack is None else 1000*(ack-(c+epoch)),observed_ms=None if ack is None else 1000*(ack-h),
                        observed_close_to_publication_ms=1000*(f['ready_host']-hc),post_ms=1000*(f['filter_host']-f['post_started'])))
    debt=(host-epoch-t)*1000;primary=met[:60];cent=np.array([m['observed_host'] for m in met])
    p=lambda k:p95([np.inf if m[k] is None else m[k] for m in primary])
    debt95=p95(debt);end=debt[-1];rtf=t[-1]/(host[-1]-host[0]);fps=(len(cent)-1)/(cent[-1]-cent[0]);period=p95(np.diff(cent)*1000)
    health=bool(debt95<=10 and end<=20 and rtf>=.98 and fps>=29.4 and period<=45 and sum(m['observed_ms'] is not None for m in primary)>=57)
    R=rot(t).as_matrix();height=(pos-np.einsum('tij,j->ti',R,D['camera_offset_m']))[:,2];tilt=np.degrees(np.arccos(np.clip(R[:,2,2],-1,1)))
    geom={str(h):dict(height=float(height[t<=h+1e-9].min()),tilt=float(tilt[t<=h+1e-9].max())) for h in (2.,2.48)}
    return dict(rid=rid,arm=arm,geometry=geom,decision_p95_ms=p95(decision_ms),decision_times_ms=decision_ms,at_use=sum(q['at_use_correct'] for q in primary),at_use_timely=sum(q['at_use_correct_timely'] for q in primary),rtf=rtf,fps=fps,p95_period=period,p95_debt=debt95,end_debt=end,receipts=len(sel),primary_receipts=sum(m['observed_ms'] is not None for m in primary),
                primary_correct=sum(m['correct'] for m in primary),primary_visible=sum(m['visible'] for m in primary),on_time=sum(m['observed_ms'] is not None and m['observed_ms']<=1000/30 for m in primary),
                common_p95=p('common_ms'),observed_p95=p('observed_ms'),close_pub_p95=p('observed_close_to_publication_ms'),post_p95=p('post_ms'),triggers=triggers,qualified=health,
                primary_psnr=np.mean([m['full'] for m in primary]),primary_crop=np.mean([m['crop'] for m in primary]),frames=met)
if __name__=='__main__':
    co,rid,arm,dest=sys.argv[1:];result=verify(co,rid,arm);folder=Path(dest);folder.mkdir(exist_ok=True,parents=True);(folder/(rid+'-'+arm+'.json')).write_text(json.dumps(result,sort_keys=True,default=lambda x:x.item())+'\n')
    print({k:v for k,v in result.items() if k!='frames'},flush=True)
