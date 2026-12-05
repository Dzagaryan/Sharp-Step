from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,sys,json
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent
PROJ=HERE.parents[3];RUNS=PROJ/'runs';OLD=RUNS/'sharpstep-campaign-20261128'
sys.path.insert(0,str(OLD/'image-noise-confirm'))
import capture_area as optics
from render import Renderer,quadrature,to_uint8,save_npz
sys.path[:0]=[str(PROJ/'restoration'),str(PROJ)]
from evaluate_feature_tracks import grayscale,reference_tracks,follow_tracks
sys.path.insert(0,str(OLD/'student-restoration/heavy-specialist/portable'))
from scorer import Scorer,causal_fields
CORPUS=RUNS/'go2-gs-corpus-v1';CORES=(10,12,14)
SPECS=json.loads((CORPUS/'design.json').read_text())['clips']
def write_one(s,net):
    k=s['clip_id'];dest=HERE/'images'
    if all((dest/f'{k}-{j}.npz').is_file() for j in (38,98)):return
    motion=CORPUS/'motion'/f'{k}.npz'
    camera=Renderer(motion,s['scene_seed'],True);optics.HERE=HERE;optics.correct(camera,k)
    assert json.loads((HERE/'geometry'/f'{k}.json').read_text())==json.loads((OLD/'area-development/geometry'/f'{k}.json').read_text())
    integrator=optics.SpatialIntegrator(camera,2)
    with np.load(motion) as v:gyro=v['imu'];times=v['time_s']
    for j in (38,98):
        path=dest/f'{k}-{j}.npz'
        if path.exists():continue
        ids=np.arange(j,j+12);centers=camera.centers[ids]
        origins,rots=camera.poses(centers);ex,w=quadrature(centers,20,48)
        guides,counts=causal_fields(times,gyro,centers)
        bank={k:[] for k in ('sharp','noisy','photon','candidate')};depth=[]
        for f,org,rot,t,g in zip(ids,origins,rots,ex,guides):
            target,raw=optics.radiance(integrator,(org,rot),camera.poses(t),w)
            rng=np.random.default_rng([9015717,s['seed'],int(f)])
            noise=to_uint8((rng.poisson(2500*raw)+rng.normal(0,3,raw.shape))/2500)
            bank['sharp'].append(to_uint8(target));bank['noisy'].append(noise)
            for name,img in net.predict(noise,g,('photon','candidate')).items():bank[name].append(img)
            camera.paint(org,rot);depth.append(camera.depth.copy())
        bank={s:np.stack(v) for s,v in bank.items()};depth=np.stack(depth)
        gray=grayscale(bank['sharp'])
        for name,maxd in [('all',None),('near1',1.)]:
            truth,det,distance=reference_tracks(gray[0],depth,origins,rots,max_depth=maxd)
            bank[name+'_truth']=truth;bank[name+'_depth']=distance
            if name=='near1':bank['near1_sharp']=follow_tracks(gray,truth,2.)[0][-1] if len(distance) else np.empty(0,bool)
        save_npz(path,dict(**bank,field=guides,frame=ids,counts=counts,centers=centers))
        print(k,j,flush=True)
def lane(ix,split):
    os.sched_setaffinity(0,{CORES[ix]});cv2.setNumThreads(1)
    net=Scorer(threads=1)
    for s in [s for s in SPECS if s['split']==split][ix::3]:write_one(s,net)
if __name__=='__main__':
    split=sys.argv[1];assert split in ('train','validation')
    if split=='validation':assert (HERE/'FROZEN.json').exists()
    with ProcessPoolExecutor(3) as p:list(p.map(lane,range(3),[split]*3))
