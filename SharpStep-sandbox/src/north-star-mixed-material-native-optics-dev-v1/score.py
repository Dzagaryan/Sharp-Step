import json,sys
from pathlib import Path
import numpy as np,cv2
R=Path(__file__).resolve().parent;RUNS=R.parent;LIVE=RUNS/'north-star-mixed-material-native-dev-v1'
sys.path.insert(0,str(RUNS/'north-star-wide-adc-phase-optics-dev-v1'))
from measure import render_times,calibrated
from material import at
read=lambda p:json.loads(p.read_text())
def load(rid,kind,arm):
    d=read(LIVE/'design.json');spec=next(s for s in d['clips'] if s['clip_id']==rid)
    p=LIVE/'cases'/f'{rid}-{kind}-{arm}'
    assert (p/'finished.txt').is_file()
    with np.load(p/'physics/trajectory.npz') as z:
        t=z['time_s'];pos=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
    with np.load(p/'physical-target.npz') as z:mt=z['time_s'];xyz=z['measured_xyz']
    with np.load(p/'vision/frames.npz') as z:
        raw=z['raw'];post=z['enhanced'];c=z['centers_s'];subs=z['subframe_s'];ms=z['ms']
    assert np.all(ms==8)
    np.testing.assert_allclose(c,(np.arange(72)+.5)/30,rtol=0,atol=1e-9)
    with np.load(p/'vision/motor-rgb.npz') as z:used=z['frame_id'];np.testing.assert_array_equal(z['rgb'],post[used])
    color,cmeta=at(p,d,spec,kind)
    data,ph,h,sharp=render_times(d,spec,kind,p,c,raw,post,t,pos,q,mt,xyz,color)
    e=read(p/'events.json')
    with np.load(p/'actors.npz') as z:actors={k:z[k] for k in z}
    return dict(d=data,ph=ph,raw=raw,post=post,sharp=sharp,used=used,t=t,pos=pos,q=q,mt=mt,xyz=xyz,frames=e['frames'],actors=actors)
def run(rid,kind):
    arms=('P0','M0');cases={a:load(rid,kind,a) for a in arms};ref,alt=[cases[a] for a in arms]
    np.testing.assert_array_equal(ref['xyz'],alt['xyz'])
    eq=np.all(ref['pos']==alt['pos'],axis=1)&np.all(ref['q']==alt['q'],axis=1)
    diff=np.flatnonzero(~eq);first=None if len(diff)==0 else float(ref['t'][diff[0]])
    i=72 if first is None else sum(x['closed_native_s']<first-1e-10 for x in ref['frames'])
    for key in ('raw','post','sharp'):np.testing.assert_array_equal(ref[key][:i],alt[key][:i])
    ad=np.flatnonzero(np.any(ref['actors']['body_request']!=alt['actors']['body_request'],axis=1))
    first_yaw=None if len(ad)==0 else int(ad[0])
    if first_yaw is not None:
        assert first is None or first>=first_yaw/50-1e-9
        np.testing.assert_array_equal(ref['actors']['raw_actor'][:first_yaw],alt['actors']['raw_actor'][:first_yaw])
    data={n:cases[n]['d'] for n in arms};w=[]
    for j in range(0,72,12):
        xyz,labels=calibrated.landmarks(data['P0'],j);win=calibrated.score_window(xyz,labels,data,j)
        win.pop('world_xyz');win.pop('ids');w.append(win)
    photos={}
    for a,v in cases.items():
        photos[a]={};ph=v['ph'];used=set(map(int,v['used']));photos[a]['motor_received']=len(used);photos[a]['full_motor_windows']=sum(all(k in used for k in range(j,j+12)) for j in range(0,60,12))
        for span,sl in [('primary',slice(0,60)),('tail',slice(60,72)),('equal_prefix',slice(0,i)),('all',slice(None,None))]:
            photos[a][span]={mode:{crop:float(np.mean(np.asarray(values)[sl])) if len(np.asarray(values)[sl]) else None for crop,values in parts.items()} for mode,parts in ph.items()}
    stages={}
    for n,rows in [('primary',w[:5]),('tail',w[5:]),('whole_prefix_windows',[row for row in w if row['first']+12<=i])]:
        sr={};coverage={label:sum(row[label] for row in rows) for label in ('initial','common_visible','common_sharp')}
        coverage['supported_windows']=sum(row['common_sharp']>0 for row in rows);coverage['windows']=len(rows)
        for a in arms:
            sr[a]={}
            for mode in ('raw','post'):
                sr[a][mode]={}
                for field,weight in [('epe','common_sharp'),('retention','common_sharp'),('all_epe','initial'),('all_retention','initial')]:
                    pairs=[(row['arms'][a]['scores'][mode][field],row[weight]) for row in rows if row[weight]]
                    sr[a][mode][field]=dict(window_mean=float(np.mean([x for x,n in pairs])) if pairs else None,point_mean=float(np.average([x for x,n in pairs],weights=[n for x,n in pairs])) if pairs else None)
        stages[n]=dict(coverage=coverage,arms=sr)
    result=dict(rid=rid,kind=kind,identical_prefix_frames=i,first_pose_divergence_s=first,first_distinct_body_tick=first_yaw,photo=photos,stages=stages,windows=w)
    (R/'pairs').mkdir(exist_ok=True);(R/'pairs'/f'{rid}-{kind}.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
if __name__=='__main__':run(*sys.argv[1:])
