import sys
from rgb import *
sys.path[:0]=[str(STAND/'control_gs'),str(RUNS/'north-star-window-learned-v1'),str(RUNS/'north-star-wall-clock-v1'),str(RUNS/'north-star-collider-scene-dev-v1')]
from shared import read,save,lock_time
from render import Renderer,quadrature
from scene_v2 import textures
from gather_launcher import load
from tile_noise import TileNoise
COV=RUNS/'north-star-window-train-coverage-v1';HIST=RUNS/'north-star-window-train-v1';CORP=RUNS/'go2-gs-corpus-v1'

def capture(spec):
    name=spec['clip'];seed=spec['scene_seed']
    view=Renderer(CORP/'motion'/(name+'.npz'),seed,True);view.atlas=textures(seed);view.call=load()
    cam=TileNoise(seed,1000,'serial',pin=False)
    with np.load(HIST/'cases'/(name+'.npz')) as z:rep=dict(zip(z['frame_id'],z['raw8']))
    rows=[];verified=0
    for w in spec['windows']:
        start=w['start'];center=float(view.centers[start]);lock=lock_time(center)
        ready=native_times(start);ids=latest_pair(start,ready,lock);raw={}
        for i in ids:
            times,_=quadrature(np.array([view.centers[i]]),8,24);total=np.zeros_like(view.linear,dtype='f8')
            for p,r in zip(*view.poses(times[0])):
                view.paint(p,r);total+=view.linear
            cam.prepare(i,8);raw[i]=cam.acquire(total/24,i,8)
            if i in rep:np.testing.assert_array_equal(raw[i],rep[i]);verified+=1
        h=audit_pair(raw,ids,ready,lock,[8]*start)
        rows.append(dict(start=start,center_s=center,cutoff_s=lock,history=h))
    cam.close()
    return dict(route=name,checked_past_raw=verified,windows=rows)

if __name__=='__main__':
    jobs=int(sys.argv[2]);shard=int(sys.argv[1]);(HERE/'training-history').mkdir(exist_ok=True)
    for spec in read(COV/'schedule.json')['cases'][shard::jobs]:
        path=HERE/'training-history'/(spec['clip']+'.json')
        save(path,capture(spec))
