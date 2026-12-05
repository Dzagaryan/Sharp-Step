from pathlib import Path
import sys,time
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from analyze_geometry import *
def material(spec):
    key=spec['clip_id'];src=here/'motion'/(key+'.npz');out=here/'images'/key
    if (out/'complete.json').exists():return
    state=read(here/'outcomes'/(key+'.json'))
    windows=[start for start in (38,98) if set(range(start,start+12)).issubset(state['eligible_frames'])]
    out.mkdir(parents=True,exist_ok=True)
    rd=here/'stereo'/key;rd.mkdir(parents=True,exist_ok=True)
    if windows:
        cam=reference.Renderer(src,spec['scene_seed'],True)
        reference.area.HERE=here;reference.area.correct(cam,key);cam.call=optics.fast_sharp()
        def right(t):
            p,r=cam.poses(t);return p-.1*r[:,:,1],r
    for start in windows:
        idx=np.arange(start,start+12);ts=cam.centers[idx];pos,rot=cam.poses(ts)
        sharp=[];prev=[];depth=[];eye=[]
        for j,t in enumerate(ts):
            sharp.append(reference.to_uint8(optics.integrated(cam,cam.poses,t,0)))
            cam.paint(pos[j],rot[j]);depth.append(cam.depth.copy().astype('f4'))
            for dest,pose,salt in ((prev,cam.poses,613393),(eye,right,1613393)):
                rad=optics.integrated(cam,pose,t,8)
                sampler=optics.TileNoise(spec['seed']+salt,200,'serial',pin=False);sampler.prepare(start+j,8)
                dest.append(sampler.acquire(rad,start+j,8));sampler.close()
        depth=np.stack(depth);truth,n=reference.anchors(sharp[0],depth,pos,rot)
        # Match the 13-slot old record layout; cold observation is still counted exactly once.
        # The required prefix slot contains no additional observation; all estimator methods select last 12 only.
        np.savez(out/f'{start}.npz',raw_200_8=np.stack(prev),sharp=np.stack([sharp[0],*sharp]),centers=np.r_[ts[0],ts],truth=truth,n_all=n)
        np.savez(rd/f'{start}.npz',raw_200_8=np.stack(eye),depth=depth,centers=ts,reference_camera_rot=rot,reference_camera_xyz=pos)
    write(out/'complete.json',dict(eligible=state['eligible_frames'],windows=windows))
def lane(i):
    bind(i)
    for spec in read(here/'design.json')['clips'][i::4]:
        while not (here/'outcomes'/(spec['clip_id']+'.json')).exists():time.sleep(1.)
        material(spec);print(spec['clip_id'],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
