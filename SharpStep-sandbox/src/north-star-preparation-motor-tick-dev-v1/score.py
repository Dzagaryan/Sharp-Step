"""Сверка исполнения PRE, точных 12D, фотоэлектронов и проекции реальной цели."""
import hashlib,json,sys
from pathlib import Path
import numpy as np,cv2
from scipy.spatial.transform import Slerp,Rotation
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'north-star-wide-adc-servo-integration-dev-v1'))
from camera import marker,observe
from world import make_view,geometry,render
sys.path.insert(0,str(R/'north-star-photometric-gain-dev-v1'))
from gain import sensor_counts
from photon_restore import filter_rgb
from roi import detect,predict,ff
D=json.loads((H/'design.json').read_text());cv2.setNumThreads(1)
def read(p):return json.loads(p.read_text())
def data(p):
    with np.load(p) as z:return {k:z[k] for k in z}
def digest(buf):return hashlib.sha256(np.ascontiguousarray(buf)).hexdigest()
def p95(nums):return float(np.quantile(nums,.95,method='higher'))
def close(x,y):
    if x is None or y is None:return x is None and y is None
    return np.allclose(x,y,rtol=0,atol=1e-8)
def audit(rid,arm):
    p=H/'cases'/f'{rid}-{arm}';e=read(p/'events.json');w=read(p/'wire.json')
    frames=e['frames'];acts=e['acts'];s=data(p/'physics/trajectory.npz');t=s['time_s'];actor=data(p/'actors.npz');target=data(p/'physical-target.npz');wall=data(p/'wall-clock.npz');host=wall['host_s'];epoch=float(wall['epoch'])
    spec=next(z for z in D['clips'] if z['clip_id']==rid)
    assert len(acts)==124 and actor['raw_actor'].shape==(124,12) and len(w['sent'])==8
    np.testing.assert_allclose(t,np.arange(497)/200,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(wall['time_s'],t);np.testing.assert_array_equal(target['time_s'],t)
    np.testing.assert_array_equal(actor['joint_target'],s['joint_target_issued_rad'][0,1:]);np.testing.assert_array_equal(actor['body_request'],s['body_command_m_s_rad_s'][0,1:])
    np.testing.assert_array_equal(s['joint_target_issued_s'],s['joint_target_applied_s']);np.testing.assert_allclose(s['joint_target_applied_s'][1:],actor['time_s'],rtol=0,atol=1e-10)
    assert np.max(abs(target['commanded_xyz']-target['measured_xyz']))<1e-5
    assert all(a['hit'] and 'moving_target' in a['path'] and abs(a['expected_m']-a['distance'])<.001 for row in read(p/'target-witness.json')['rays'] for a in row['hits'])
    sensors=np.array(w['sensors']);np.testing.assert_array_equal(sensors[:,2],s['imu'][0,:,2]);np.testing.assert_array_equal(sensors[:,0],t)
    for stream in w['received'].values():
        assert len(stream)==8
        for orig,rcv,sent in zip(spec['packets'],stream,w['sent'],strict=True):
            buf=bytes.fromhex(sent['hex']);assert json.loads(buf)==orig and all(rcv[k]==v for k,v in orig.items())
            assert hashlib.sha256(buf).hexdigest()==rcv['sha']==sent['sha']
            assert abs(sent['native']-orig['issue'])<1e-8 and abs(rcv['received_native']-orig['issue']-.005)<1e-8
            assert sent['end']<=rcv['received_host'] and rcv['received_native']<orig['apply']-.1
    full=data(p/'vision/frames.npz');mon=data(p/'vision/motor-rgb.npz');adc=np.load(p/'vision/adc14.npy',mmap_mode='r')
    monmap={j:a for a in acts for j in a['monitor']};assert list(monmap)==mon['frame_id'].tolist();np.testing.assert_array_equal(mon['rgb'],full['enhanced'][mon['frame_id']])
    selected={a['selected']:a for a in acts if a['selected'] is not None}
    ordinary=0.;cursor=0;retired=[];monitored=0
    for a,req in zip(acts,actor['body_request'],strict=True):
        pol=a['poll_host'];tt=a['sim'];assert pol<=a['issued_host']<=a['applied_host']
        expected=[]
        while cursor<72:
            f=frames[cursor];rp=f['roi_published'];fp=f['full_published']
            if fp<=pol or rp is not None and rp<=pol:expected.append(cursor);cursor+=1
            else:break
        assert expected==a['released'] and a['selected']==(expected[-1] if expected else None)
        retired.extend(expected[:-1])
        for j in a['monitor']:assert frames[j]['full_published']<=pol and j==monitored;monitored+=1
        if expected:
            j=expected[-1];f=frames[j];isfull=f['full_published']<=pol;assert a['source']==('full' if isfull else 'roi')
            left,right=a['span'];assert a['payload_sha']==digest(full['enhanced'][j,:,left:right])
            assert close(a['marker'],f['full_marker' if isfull else 'roi_marker']) and a['source_published']==f['full_published' if isfull else 'roi_published']
            if a['marker'] is not None:ordinary=float(np.clip(-2.4*((a['marker'][0]-191.5)/220.8-D['angular_reference_tangent']),-.7,.7))
        motion=[d for d in w['received']['motor'] if d['received_host']<=pol and d['received_native']<=tt+1e-10]
        assert a['plan_sequences']==[d['seq'] for d in motion] and a['plan_yaw']==ff(motion,tt)
        assert abs(a['ordinary']-ordinary)<1e-10 and abs(req[2]-np.clip(a['plan_yaw']+ordinary,-1,1))<1e-6
    grouping=np.zeros(72,int)
    for g in e['groups']:
        j=g['i'];a=g['first'];b=a+g['n'];ts=full['subframe_s'][j,a:b];assert grouping[j]==a and ts[0]==g['first_s'] and ts[-1]==g['last_s'] and ts[-1]<=g['native_s']+1e-10;grouping[j]=b
    assert np.all(grouping==24)
    pos=s['camera_position_m'][0];quat=s['camera_orientation_wxyz'][0];rot=Slerp(t,Rotation.from_quat(quat[:,[1,2,3,0]]));xyz=target['measured_xyz']
    interp=lambda u,v:np.column_stack([np.interp(u,t,col) for col in v.T])
    view=make_view(D,spec['scene_seed']);view.lens[:2]=220.8
    def true_u(u):
        geometry(D,view,interp([u],xyz)[0]);view.paint(interp([u],pos)[0],rot([u]).as_matrix()[0])
        pix=np.where(view.ids==3)[1];return len(pix),float(pix.mean()) if len(pix) else None
    rows=[]
    for i,(f,pre) in enumerate(zip(frames,w['pre'],strict=True)):
        c=(i+.5)/30;lock=f['lock_s'];times=full['subframe_s'][i];mode='S' if arm=='F' else arm
        assert abs(lock-np.floor((c-.020)*200+1e-8)/200)<1e-8 and pre['end']<np.interp(c-.004,t,host)
        hist=[(a['selected'],a['marker'][0]) for a in acts if a['marker'] is not None and a['sim']<=lock+1e-10 and a['applied_host']<=pre['start']]
        sensed=[(tt,v) for tt,h,v in sensors if tt<=lock+1e-10 and h<=pre['start']]
        obs=[d for d in w['received']['observer'] if d['received_native']<=lock+1e-10 and d['received_host']<=pre['start']]
        pred=predict(i,lock,mode,hist,sensed if mode in ('S','P') else [],obs if mode in ('C','P') else [])
        assert all(close(v,pre[k]) for k,v in pred.items());assert pre['end']<=f['rendered_host']
        predS=predict(i,lock,'S',hist,sensed,[])
        predP=predict(i,lock,'P',hist,sensed,obs)
        np.testing.assert_allclose(times,c+((np.arange(24)+.5)/24-.5)*.008,rtol=0,atol=1e-10)
        assert f['exposure_ms']==8 and f['levels']==[1000]*24
        acc=np.zeros((216,384,3),'f8')
        for px,rr,tx in zip(interp(times,pos),rot(times).as_matrix(),interp(times,xyz),strict=True):
            geometry(D,view,tx);view.paint(px,rr);acc+=view.linear.astype('f8')
        acc/=24;assert digest(acc)==f['linear_sha']
        shot,noise,dose=sensor_counts(acc,spec['scene_seed'],i,8,np.array(f['levels']))
        codes=np.rint(np.clip(np.minimum(shot,16383)+noise,0,16383)).astype('u2');np.testing.assert_array_equal(codes,adc[i])
        white=int(np.clip(np.rint(np.quantile(codes[:,:,1],.9)*255/180),32,16383));assert white==f['white']
        raw=np.rint(np.minimum(255.*codes.astype('f8')/white,255)).astype('u1');np.testing.assert_array_equal(raw,full['raw'][i])
        rgb=filter_rgb(raw,white,8);np.testing.assert_array_equal(rgb,full['enhanced'][i])
        complete=marker(rgb);assert close(complete,f['full_marker'])
        l,r=pre['left'],pre['right']
        if arm!='F':
            assert f['roi_sha']==digest(rgb[:,l:r]);assert close(detect(rgb[:,l:r],l),f['roi_marker'])
        assert f['rendered_host']<=f['post_started']<=f['filter_host']<=f['ready_host']<=f['full_published']<=f['observe_host']
        if f['roi_published'] is not None:assert f['post_started']<=f['roi_ready']<=f['roi_published']<=f['filter_host']
        ctr_area,ctr_u=true_u(c);gt=render.to_uint8(view.linear);err=(rgb.astype('f8')-gt)/255;psnr=float(-10*np.log10(np.mean(err**2)))
        a=selected.get(i);mon_a=monmap.get(i);use_area=0;use_err=None;aim=None
        if a:
            use_area,u=true_u(a['sim'])
            if use_area>=25:
                aim=abs(float(np.degrees(np.arctan((u-191.5)/220.8)-np.arctan(D['angular_reference_tangent']))))
                if a['marker'] is not None:use_err=abs(a['marker'][0]-u)
        elapsed=lambda entry:None if entry is None else 1000*(entry['applied_host']-(epoch+c))
        rows.append(dict(i=i,tick=a['tick'] if a else None,monitor_tick=mon_a['tick'] if mon_a else None,kind=a['source'] if a else None,
            visible=ctr_area>=25,at_use_area=use_area,err=use_err,correct=use_err is not None and use_err<=16,aim_deg=aim,
            age=elapsed(a),monitor_age=elapsed(mon_a),correct_33=use_err is not None and use_err<=16 and elapsed(a)<=1000/30,
            raw_to_full_ms=1000*(f['full_published']-f['post_started']),raw_to_roi_ms=None if f['roi_published'] is None else 1000*(f['roi_published']-f['post_started']),
            roi_good=f['roi_marker'] is not None,roi_disagrees=f['roi_marker'] is not None and not close(complete,f['roi_marker']),
            roi_bias=abs(f['roi_marker'][0]-complete[0]) if f['roi_marker'] is not None and complete is not None else None,
            own_saved_tick=bool(a and mon_a and a['tick']<mon_a['tick']),choice_diff=predS['left']!=predP['left'],
            center_diff=abs(predS['predicted']-predP['predicted']),psnr=psnr))
    debt=(host-epoch-t)*1000;observed=np.interp((np.arange(72)+.5)/30,t,host)
    return dict(route=rid,arm=arm,rows=rows,monitor=len(monmap),used=len(selected),retired=retired,fps=71/(observed[-1]-observed[0]),rtf=t[-1]/(host[-1]-host[0]),p95_debt=p95(debt),last_debt=float(debt[-1]),p95_period=p95(np.diff(observed)*1000),wire_packets=len(w['sent']),min_lead_ms=min((q['apply']-q['received_native'])*1000 for q in w['received']['observer']))
if __name__=='__main__':
    rid,arm,dest=sys.argv[1:];result=audit(rid,arm);dst=H/dest;dst.mkdir(exist_ok=True);(dst/f'{rid}-{arm}.json').write_text(json.dumps(result,sort_keys=True,default=lambda x:x.item())+'\n')
