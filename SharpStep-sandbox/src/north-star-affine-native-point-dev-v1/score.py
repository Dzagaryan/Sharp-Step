"""Проверка каждого RGB, 3D видимости и связи с фактическим 12-мерным действием."""
import importlib.util,json,sys
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from point import Consumer
from ray import Ray
H=Path(__file__).resolve().parent;FULL=H.parent/'north-star-native-full-proprioception-dev-v1'
sys.path.insert(0,str(FULL))
s=importlib.util.spec_from_file_location('previous_optical_audit',FULL/'audit_case.py')
op=importlib.util.module_from_spec(s);s.loader.exec_module(op)
D=json.loads((H/'design.json').read_text())
def read(p):return json.loads(p.read_text())
def policy(path,samples,actors,acts,vis,frames,arm,d,marker,risk,models):
    w=Consumer(arm=='affine');y=0.;times=[]
    for k,a in enumerate(acts):
        assert a['selected']==(max(a['released']) if a['released'] else None)
        if a['selected'] is not None:
            i=a['selected'];assert frames[i]['ready_host']<=a['poll_host']+1e-4
            v=w.eat(i,vis['enhanced'][i]);assert v==a['point']
            y=0. if v['xy'] is None else float(np.clip(-2.4*((v['xy'][0]-d['cx_px'])/d['wide_fx_px']-d['angular_reference_tangent']),-.7,.7))
            assert a['poll_host']<=a['point_start']<=a['point_end']<=a['control_end']
        else:assert a['point'] is None
        assert not a['active'] and not a['trigger'] and a['risk'] is None
        assert a['control_end']<=a['issued_host']<=a['applied_host'] and abs(a['yaw']-y)<1e-9 and abs(actors['body_request'][k,2]-y)<1e-7
        times.append((a['control_end']-a['poll_host'])*1000)
    return [],times
def score(rid,arm):
    path=H/'cases'/f'{rid}-{arm}';c=next(v for v in D['clips'] if v['clip_id']==rid)
    cv2.setNumThreads(1)
    with patch.object(op,'ROOT',H),patch.object(op,'D',D),patch.object(op,'verify_policy',policy):
        before=op.verify('cases',rid,arm)
    meta=read(path/'events.json');acts=meta['acts'];events=meta['frames'];witness=read(path/'static-rail-witness.json')
    assert all(q['hit'] and 'right_near_rail' in q['path'] and abs(q['distance']-.46)<1e-4 for q in witness),witness
    geom=Ray(D,c,path);sel={a['selected']:a for a in acts if a['selected'] is not None};ref=None;rows=[]
    onset=next((a for a in acts if a['point'] and a['point']['mode']=='assigned'),None)
    if onset:ref=geom.anchor((onset['selected']+.5)/30,onset['point']['xy'])
    for z in before['frames']:
        i=z['i'];v=sel.get(i);xy=None if v is None or v['point']['xy'] is None else np.array(v['point']['xy']);c0=(i+.5)/30
        r=dict(frame_id=i,act=None if v is None else v['tick'],mode='unreceived' if v is None else v['point']['mode'],xy=None if xy is None else xy.tolist(),center_s=c0,common_ms=z['common_ms'],observed_ms=z['observed_ms'],pub_ms=z['observed_close_to_publication_ms'],post_ms=z['post_ms'],
            ready_to_poll_ms=None,
            tracker_ms=None if v is None else 1000*(v['point_end']-v['point_start']),yaw=None if v is None else v['yaw'])
        if v is not None:r['ready_to_poll_ms']=1000*(v['poll_host']-events[i]['ready_host'])
        for moment,t in [('center',c0),('act',None if v is None else v['sim'])]:
            truth=None;analytic=None
            if ref and i>=onset['selected'] and ref['qualified'] and t is not None:
                truth=geom.project(t,ref)
                if ref.get('exact_valid'):analytic=geom.at(t,ref)
            r[moment+'_truth']=None if truth is None else truth.tolist()
            r[moment+'_analytic_truth']=None if analytic is None else analytic.tolist()
            for tag,uv in [('',truth),('_analytic',analytic)]:
                r[moment+tag+'_error_px']=None if xy is None or uv is None else float(np.linalg.norm(xy-uv))
            r[moment+'_aim_error_deg']=None if truth is None else float(abs(np.degrees(np.arctan((truth[0]-D['cx_px'])/D['wide_fx_px'])-np.arctan(D['angular_reference_tangent']))))
        rows.append(r)
    return dict(route=rid,arm=arm,anchor=ref,first_frame=None if onset is None else onset['selected'],rows=rows,clock={k:before[k] for k in ('rtf','fps','p95_period','p95_debt','end_debt','qualified','receipts','primary_receipts')},rails=witness,retired=[i for a in acts for i in a['retired']],actual_actions=len(acts))
if __name__=='__main__':
    rid,arm,out=sys.argv[1:]
    p=Path(out);p.mkdir(exist_ok=True,parents=True);(p/f'{rid}-{arm}.json').write_text(json.dumps(score(rid,arm),sort_keys=True,allow_nan=False)+'\n')
