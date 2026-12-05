"""Реконструкция физики, RGB, доставленной IMU/команды, координаты и выданной yaw."""
import importlib.util,json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np,cv2
from control_prediction import command_only,measured
from predict import predictions
H=Path(__file__).resolve().parent;P=H.parent/'north-star-ready-point-prospective-v1'
s=importlib.util.spec_from_file_location('previous_rgb_score',P/'score.py');p=importlib.util.module_from_spec(s);s.loader.exec_module(p)
D=json.loads((H/'design.json').read_text())
def policy(path,samples,actors,acts,vis,frames,arm,d,marker,risk,models):
    mode=arm.split('-')[1];consumer=p.ready.original.Consumer(True);prev=None;pid=-1
    with np.load(path/'delivery.npz') as z:
        ts=z['gyro_native'];hs=z['gyro_host'];wg=z['gyro_value'];tc=z['command_native'];hc=z['command_host'];body=z['command_value']
    np.testing.assert_array_equal(ts,samples['time_s']);np.testing.assert_array_equal(wg,samples['imu'][0,:,:3]);np.testing.assert_allclose(tc,actors['time_s'],atol=1e-12,rtol=0);np.testing.assert_array_equal(body,actors['body_request'])
    ah=np.array([a['applied_host'] for a in acts]);assert np.all(hc>=ah) and np.all(np.diff(hc)>0) and np.all(np.diff(hs)>0)
    for i,f in enumerate(frames):assert consumer.eat(i,vis['enhanced'][i])==f['worker']['point']
    yaw=0.;tim=[];past=-1
    for k,a in enumerate(acts):
        i=a['selected'];poll=a['poll_host'];t=a['sim'];xy=None if a['point'] is None else a['point']['xy']
        assert a['retired']==a['released'][:-1] and i==(a['released'][-1] if a['released'] else None)
        assert poll<=a['predict_start']<=a['predict_end']==a['control_end']<=a['issued_host']<=a['applied_host']
        if i is not None:
            assert i>past and frames[i]['worker']['point']==a['point'] and frames[i]['worker']['published']<=poll;past=i
            earlier=prev if pid+1==i else None
            if xy is None:
                assert a['control_xy'] is None;yaw=0.
            else:
                sm=(ts<=t+1e-12)&(hs<=poll);cm=(tc<=t+1e-12)&(hc<poll)
                # No event may see its own or any later motor request.
                assert not cm[k:].any();ss=list(zip(ts[sm],hs[sm],wg[sm]));cc=list(zip(tc[cm],hc[cm],body[cm]))
                begin=(i+.5)/30
                if mode in ('GI','GCI'):
                    expected=measured(mode,xy,earlier,begin,t,ss,cc,poll);assert a['last_sensor_native']==(ss[-1][0] if ss else None)
                    alt=predictions(xy,earlier,begin,t,(ts[sm],hs[sm],wg[sm].astype('f8'),tc[cm],hc[cm],body[cm].astype('f8'),poll))[mode]
                    np.testing.assert_allclose(expected,alt,atol=1e-10,rtol=0)
                elif mode=='C':expected=command_only(xy,begin,t,cc,poll);assert a['last_sensor_native'] is None
                else:expected=xy;assert a['last_sensor_native'] is None
                if mode in ('C','GCI'):assert a['last_command_native']==(cc[-1][0] if cc else None)
                else:assert a['last_command_native'] is None
                np.testing.assert_allclose(expected,a['control_xy'],atol=1e-10,rtol=0)
                yaw=float(np.clip(-2.4*((expected[0]-d['cx_px'])/d['wide_fx_px']-d['angular_reference_tangent']),-.7,.7))
            pid=i;prev=xy
        else:assert a['control_xy'] is None
        assert a['tick']==k and abs(a['yaw']-yaw)<1e-9 and abs(actors['body_request'][k,2]-yaw)<1e-7
        tim.append(1000*(a['control_end']-poll))
    return [],tim
def score(rid,arm):
    with patch.multiple(p,H=H,D=D),patch.object(p.ready,'policy',policy):v=p.score(rid,arm)
    path=H/'cases'/(rid+'-'+arm);acts=json.loads((path/'events.json').read_text())['acts'];by={a['selected']:a for a in acts if a['selected'] is not None}
    for r in v['rows']:
        i=r['frame_id'];a=by.get(i);x=None if a is None else a['control_xy']
        r.update(control_xy=x,hold_act_error=r['act_error_px'],predict_ms=None if a is None or x is None else 1000*(a['predict_end']-a['predict_start']),sample_to_motor_ms=None if a is None or a['last_sensor_native'] is None else (a['sim']-a['last_sensor_native'])*1000,command_to_motor_ms=None if a is None or a['last_command_native'] is None else (a['sim']-a['last_command_native'])*1000)
        for key in ('act','act_analytic'):
            g=r[key+'_truth'];r[key+'_error_px']=None if g is None or x is None else float(np.linalg.norm(np.asarray(x)-g))
    # The source error remains evaluated on its actual time rather than the future predicted coordinate.
    return v
if __name__=='__main__':
    cv2.setNumThreads(1);rid,a,out=sys.argv[1:];dst=Path(out);dst.mkdir(exist_ok=True,parents=True)
    (dst/(rid+'-'+a+'.json')).write_text(json.dumps(score(rid,a),sort_keys=True,allow_nan=False,default=lambda z:z.item())+'\n')
