"""Потенциал выбора из реально видимых кандидатов на открытых, уже проеханных траекториях."""
import argparse,json
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from selector_link import point,old_choose,cone,angles
from ray import Ray
H=Path(__file__).resolve().parent
OLD=H.parent/'north-star-ready-point-prospective-v1'
def read(p):return json.loads(p.read_text())
D=read(OLD/'design.json')
def get_candidates(rgb,gray):
    high=rgb.max(axis=-1);low=rgb.min(axis=-1)
    neutral=cv2.erode((high-low<=28).astype('u1'),np.ones((9,9),'u1'))
    mask=np.zeros_like(gray);mask[55:160,142:326]=neutral[55:160,142:326]*255
    pts=cv2.goodFeaturesToTrack(gray,80,.045,6,mask=mask,blockSize=5)
    if pts is None:return []
    old=old_choose(rgb,gray);a=angles(old)
    return [xy for xy in pts[:,0] if cone(xy)<=8 and np.all(abs(angles(xy)-a)<=[1.+1e-10,4.+1e-10])]
def process(c):
    rid=c['route'];p=OLD/'cases'/(rid+'-ready-affine');events=read(p/'events.json');acts={a['selected']:a for a in events['acts'] if a['selected'] is not None}
    with np.load(p/'vision/frames.npz') as v:rgb=v['enhanced'][:60]
    gs=cv2.cvtColor(rgb[0],cv2.COLOR_RGB2GRAY);pts=get_candidates(rgb[0],gs);initial=old_choose(rgb[0],gs)
    archive=read(OLD/'scores'/(rid+'-ready-affine.json'))['rows'][:60]
    geom=Ray(D,c,p);answers=[];states=[]
    for xy in pts:
        with patch.object(point,'assign',lambda im,gray:xy.copy()):
            tracker=point.Consumer(True);measurement=tracker.eat(0,rgb[0])
        assert measurement['xy']==xy.tolist()
        anchor=geom.anchor(1/60,xy)
        states.append((tracker,anchor,measurement))
        answers.append(dict(xy=xy.tolist(),matches_old=bool(np.array_equal(xy,initial)),qualified=bool(anchor['qualified'] and anchor.get('exact_valid')),material=anchor['material'],xyz=anchor.get('exact_xyz'),geometry_visible=0,tracker_correct=0,correct_timely_at_recorded_clock=0,own_observed_f0=measurement['xy']))
    for i in range(60):
        a=acts.get(i)
        if a is None:continue
        t=a['sim'];paint=geom.paint(t)
        with patch.object(geom,'paint',lambda t:paint):
            for j,(tracker,anchor,first) in enumerate(states):
                result=answers[j];v=tracker.eat(i,rgb[i]) if i else first
                if not result['qualified']:continue
                analytic=geom.at(t,anchor);truth=geom.project(t,anchor)
                if truth is None or analytic is None:continue
                result['geometry_visible']+=1
                correct=bool(v['xy'] is not None and np.linalg.norm(np.asarray(v['xy'])-truth)<=1.5)
                result['tracker_correct']+=int(correct)
                result['correct_timely_at_recorded_clock']+=int(correct and archive[i]['common_ms']<=1000/30)
    v=next((row for row in answers if row['matches_old']),None)
    assert v is not None
    assert v['tracker_correct']==sum(z['act_error_px'] is not None and z['act_error_px']<=1.5 for z in archive)
    assert v['correct_timely_at_recorded_clock']==sum(z['act_error_px'] is not None and z['act_error_px']<=1.5 and z['common_ms']<=1000/30 for z in archive)
    return dict(route=rid,old=v,candidates=answers,geometry_best=max([z['geometry_visible'] for z in answers],default=0),tracked_best=max([z['tracker_correct'] for z in answers],default=0),timely_best=max([z['correct_timely_at_recorded_clock'] for z in answers],default=0))
if __name__=='__main__':
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser();parser.add_argument('output');args=parser.parse_args()
    rows=[process(c) for c in D['clips'] if not c['repeat']]
    out=dict(population='6 ранее открытых ready-affine, собственные сохранённые RGB/12D',rows=rows)
    Path(args.output).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
