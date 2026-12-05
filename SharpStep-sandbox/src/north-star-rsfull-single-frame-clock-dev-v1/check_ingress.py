"""Recreate working heads from independent archived arrays, without the online ingress class."""
from collections import deque
import json
import numpy as np

def verify(path,samples,actors,acts,vis,frames,arm,design,marker,probability,models,suppress_from):
    telemetry=json.loads((path/'ingress.json').read_text());sensed=arm in ('RS','RSfull','RSfullQ');issued=arm in ('RQ','RSfullQ')
    assert telemetry['has_sensor_callback']==sensed
    assert telemetry['telemetry_invocations']==(497 if sensed else 0) and telemetry['command_copies']==(124 if issued else 0)
    t=samples['time_s'];body=actors['body_request'];js=actors['joint_target'];tt=actors['time_s'];model={k:np.asarray(v) for k,v in models[arm].items()}
    yr=0.;hist=deque(maxlen=3);last=-1000;trigs=[];timers=[]
    last_rgb=-1
    for k,a in enumerate(acts):
        tau=k/50;i=a['selected'];trigger=False;risk=None;fb=a['control_start'];fe=a['control_end'];assert fb<=a['poll_host']<=fe<=a['issued_host']<=a['applied_host']
        assert i==max((f for f in a['released'] if f>last_rgb),default=None)
        if i is not None:last_rgb=i
        assert all(frames[x]['ready_host']<=fe for x in a['released'])
        timers.append((fe-fb)*1000)
        if i is not None:
            m=marker(vis['enhanced'][i]);assert (list(m) if m else None)==a['marker']
            g=telemetry['lookups'][str(k)];assert fb<=g['entered']<=g['exit']<=fe
            if m is not None:
                u,v,area=m;yr=float(np.clip(-2.4*((u-191.5)/220.8-design['angular_reference_tangent']),-.7,.7));hist.append((tau,m))
                if len(hist)==3:
                    t0,(u0,v0,_)=hist[0];vec=[(u-191.5)/220.8,(v-107.5)/220.8,np.log(area)/6,(u-u0)/(220.8*(tau-t0)),(v-v0)/(220.8*(tau-t0))]
                    ready=True
                    if sensed:
                        pick=[]
                        for stride,lag in [(20,.020),(4,.020),(2,.005)]:
                            ix=np.flatnonzero(t[::stride]+lag<=tau+1e-10);pick.append(None if len(ix)==0 else int(ix[-1]*stride))
                        if tau<.1-1e-9 or None in pick:ready=False
                        else:
                            ii,jj,ff=pick;q=samples['joints'][0,jj].astype(float);fx=samples['contacts_n'][0,ff].astype(float)
                            if arm=='RS':
                                joints=np.r_[q[:12].reshape(3,4).mean(1),q[12:].reshape(3,4).mean(1)]
                            else:
                                history=np.flatnonzero(t[::4]+.020<=tau+1e-10)[-5:]*4
                                assert len(history)==5
                                block=samples['joints'][0,history].astype(float)
                                joints=np.r_[block[-1],block.mean(0)]
                                np.testing.assert_allclose(g['sensor']['joint_measured'],t[history],rtol=0,atol=1e-10)
                                np.testing.assert_allclose(g['sensor']['joint_release'],t[history]+.020,rtol=0,atol=1e-10)
                                assert max(g['sensor']['joint_host'])<=g['entered']
                            vec.extend(np.r_[samples['imu'][0,ii,:6].astype(float),joints,np.ravel(fx)/100.])
                            np.testing.assert_allclose(g['sensor']['measured'],t[pick],atol=1e-10,rtol=0)
                            assert max(g['sensor']['release'])<=tau+1e-10 and max(g['sensor']['host'])<=g['entered']
                    else:assert g['sensor'] is None
                    if issued and ready:
                        jsidx=np.flatnonzero(tt<tau-1e-8)[-5:]
                        if len(jsidx)!=5:ready=False
                        else:
                            np.testing.assert_allclose(g['command']['sim'],tt[jsidx],rtol=0,atol=1e-8)
                            assert g['command']['host']==acts[jsidx[-1]]['issued_host']<=g['entered']
                            bus=js[jsidx].astype(float);vec.extend(np.r_[bus[-1],bus.mean(0)])
                    if not issued:assert g['command'] is None
                    if ready:
                        np.testing.assert_allclose(vec,a['features'],atol=1e-9,rtol=0);risk=probability(model,np.asarray(vec));assert abs(risk-a['risk'])<1e-9
                        if risk>=.5 and k>=last+30:trigger=True;last=k;trigs.append(dict(frame=i,tick=k))
        active=k<last+15
        assert (risk is None)==(a['risk'] is None) and bool(a['trigger'])==trigger and active==a['active']
        suppressed=suppress_from is not None and suppress_from<=k<suppress_from+15
        assert a.get('suppressed',False)==suppressed
        y=.25*yr-.525 if active and not suppressed else yr;assert abs(y-actors['body_request'][k,2])<1e-7
    return trigs,timers
