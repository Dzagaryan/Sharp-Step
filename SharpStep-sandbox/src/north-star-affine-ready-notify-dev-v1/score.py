"""Независимо реконструирует фотонные входы, последовательность ориентира и 12D."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import cv2
import numpy as np
H=Path(__file__).resolve().parent
prior=H.parent/'north-star-affine-native-point-dev-v1'
sys.path.insert(0,str(prior))
def load(name):
    spec=importlib.util.spec_from_file_location('previous_'+name,prior/(name+'.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
original=load('score')
D=json.loads((H/'design.json').read_text())

def policy(path,samples,actors,acts,vis,frames,arm,d,marker,risk,models):
    schedule,tracker=arm.split('-')
    consumer=original.Consumer(tracker=='affine')
    yaw=0.;deltas=[];first=0;last=-np.inf
    if schedule=='ready':
        for i,f in enumerate(frames):
            w=f['worker']
            assert last<=f['ready_host']<=w['read_start']<=w['start']<=w['end']<=w['published']
            assert consumer.eat(i,vis['enhanced'][i])==w['point']
            last=w['published']
    for k,a in enumerate(acts):
        r=a['released'];i=a['selected']
        assert r==list(range(first,first+len(r))) and a['retired']==r[:-1]
        first+=len(r);assert i==(r[-1] if r else None)
        if i is not None:
            assert i==a['point']['id'];f=frames[i]
            if schedule=='ready':
                w=f['worker'];assert w['point']==a['point']
                assert (w['start'],w['end'],w['published'])==(a['point_start'],a['point_end'],a['point_publish'])
                assert w['published']<=a['poll_host']
            else:
                assert consumer.eat(i,vis['enhanced'][i])==a['point']
                assert f['ready_host']<=a['point_start'] and a['poll_host']<=a['point_start']<=a['point_end']<=a['control_end']
            xy=a['point']['xy']
            yaw=0. if xy is None else float(np.clip(-2.4*((xy[0]-d['cx_px'])/d['wide_fx_px']-d['angular_reference_tangent']),-.7,.7))
        else:assert a['point'] is None
        assert a['tick']==k and a['poll_host']<=a['control_end']<=a['issued_host']<=a['applied_host']
        assert not a['active'] and not a['trigger'] and a['risk'] is None
        assert abs(yaw-a['yaw'])<1e-9 and abs(actors['body_request'][k,2]-yaw)<1e-7
        deltas.append(1000*(a['control_end']-a['poll_host']))
    return [],deltas

def score(rid,arm):
    with patch.multiple(original,H=H,D=D,policy=policy):
        result=original.score(rid,arm)
    path=H/'cases'/(rid+'-'+arm);events=original.read(path/'events.json')
    acts=events['acts'];frames=events['frames'];work=arm.startswith('ready-')
    selected={a['selected']:a for a in acts if a['selected'] is not None}
    for r,f in zip(result['rows'],frames,strict=True):
        i=r['frame_id'];a=selected.get(i);w=f.get('worker')
        assert bool(w)==work
        r.update(result_available_to_poll_ms=None if a is None else 1000*(a['poll_host']-(w['published'] if work else f['ready_host'])),poll_to_applied_ms=None if a is None else 1000*(a['applied_host']-a['poll_host']),worker_publish_after_rgb_ms=None if w is None else 1000*(w['published']-f['ready_host']),worker_queue_after_rgb_ms=None if w is None else 1000*(w['start']-f['ready_host']),point_completed=bool(work or a is not None))
    return result

if __name__=='__main__':
    cv2.setNumThreads(1)
    route,arm,folder=sys.argv[1:]
    p=Path(folder);p.mkdir(exist_ok=True,parents=True)
    (p/f'{route}-{arm}.json').write_text(json.dumps(score(route,arm),sort_keys=True,allow_nan=False)+'\n')
