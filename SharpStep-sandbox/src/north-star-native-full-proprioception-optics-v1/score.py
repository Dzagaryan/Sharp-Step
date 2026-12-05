import itertools,json,sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;RUNS=R.parent;SRC=RUNS/'north-star-native-full-proprioception-dev-v1'
sys.path.insert(0,str(RUNS/'north-star-wide-adc-servo-optics-v1'))
import score_tracks as st
sys.path.insert(0,str(RUNS/'north-star-wide-adc-phase-optics-dev-v1'))
from measure import render_times
st.NATIVE=SRC
ARMS=('RSfull','RQ','RSfullQ','RS')
def load(r,a):
    p=SRC/'cases'/f'{r}-{a}';assert (p/'finished.txt').exists()
    with np.load(p/'physics/trajectory.npz') as z:t=z['time_s'];pos=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0];pose=np.column_stack([pos,q])
    with np.load(p/'vision/frames.npz') as z:rgb=z['enhanced'];raw=z['raw'];ms=z['ms'];tt=z['subframe_s']
    assert np.all(ms==8)
    with np.load(p/'vision/motor-rgb.npz') as z:ids=z['frame_id'];np.testing.assert_array_equal(rgb[ids],z['rgb'])
    with np.load(p/'physical-target.npz') as z:xyz=z['measured_xyz'];mt=z['time_s']
    with np.load(p/'actors.npz') as z:body=z['body_request'];actor=z['raw_actor'];joints=z['joint_target']
    e=json.loads((p/'events.json').read_text());closed=[f['closed_native_s'] for f in e['frames']]
    assert all(set(f['levels'])=={1000} for f in e['frames'])
    design=json.loads((SRC/'design.json').read_text());spec=next(v for v in design['clips'] if v['clip_id']==r)
    geom,photo,hashes,sharp=render_times(design,spec,'neutral',p,(np.arange(72)+.5)/30,raw,rgb,t,pos,q,mt,xyz,lambda ts:design['target_rgb']);geom.update(photo=photo,hash=hashes)
    return dict(geom=geom,sharp=sharp,rgb=rgb,raw=raw,pose=pose,t=t,xyz=xyz,body=body,actor=actor,joints=joints,ms=ms,tt=tt,closed=closed,ids=ids)
def run(r):
    d={a:load(r,a) for a in ARMS};windows=[]
    for i in st.WINDOWS:
        xyz,tags=st.landmarks(d['RSfull']['geom'],i)
        win=st.score_window(xyz,tags,{a:v['geom'] for a,v in d.items()},i)
        win.pop('world_xyz');win.pop('ids');windows.append(win)
    prefix=[]
    for a,b in itertools.combinations(ARMS,2):
        x,y=d[a],d[b];np.testing.assert_array_equal(x['t'],y['t']);np.testing.assert_array_equal(x['tt'],y['tt']);np.testing.assert_array_equal(x['xyz'],y['xyz'])
        different=np.flatnonzero(np.any(x['pose']!=y['pose'],axis=1));first=float(x['t'][different[0]]) if len(different) else None
        nd=np.flatnonzero(np.any(x['body']!=y['body'],axis=1));k=int(nd[0]) if len(nd) else len(x['body'])
        assert first is None or first>=k/50-1e-9
        for key in ('actor','joints'):np.testing.assert_array_equal(x[key][:k],y[key][:k])
        n=len(x['rgb']) if first is None else sum(v<first-1e-9 for v in x['closed'])
        for key in ('raw','rgb'):np.testing.assert_array_equal(x[key][:n],y[key][:n])
        # Independently generated sharp is deterministic from the confirmed camera and target geometry.
        np.testing.assert_array_equal(x['sharp'][:n],y['sharp'][:n])
        for key in ('full','crop8'):
            np.testing.assert_array_equal(x['geom']['photo']['post'][key][:n],y['geom']['photo']['post'][key][:n])
        prefix.append(dict(a=a,b=b,body_tick=k if k<len(x['body']) else None,pose_first_s=first,n=n))
    stages={};photo={}
    for name,ww in [('primary',windows[:5]),('tail',windows[5:])]:
        cov={k:sum(i[k] for i in ww) for k in ('initial','common_visible','common_sharp')};cov['supported']=sum(i['common_sharp']>0 for i in ww);cov['windows']=len(ww);arms={}
        for a in ARMS:
            arms[a]={}
            for key,weight in [('epe','common_sharp'),('retention','common_sharp'),('all_epe','initial'),('all_retention','initial')]:
                vals=[(w['arms'][a]['scores']['post'][key],w[weight]) for w in ww if w[weight]]
                arms[a][key]=dict(window_mean=float(np.mean([v for v,n in vals])) if vals else None,point_mean=float(np.average([v for v,n in vals],weights=[n for v,n in vals])) if vals else None)
        stages[name]=dict(coverage=cov,arms=arms)
    for a,v in d.items():
        ids=set(map(int,v['ids']));p=v['geom']['photo']
        photo[a]=dict(primary={k:float(np.mean(x[:60])) for k,x in p['post'].items()},tail={k:float(np.mean(x[60:])) for k,x in p['post'].items()},raw_primary={k:float(np.mean(x[:60])) for k,x in p['raw'].items()},
                      used=len(ids),complete_motor_windows=sum(all(j in ids for j in range(i,i+12)) for i in range(0,60,12)),sharp_sha=v['geom']['hash']['sharp'])
    (R/(r+'.json')).write_text(json.dumps(dict(route=r,photo=photo,stages=stages,prefix=prefix,windows=windows),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':run(sys.argv[1])
