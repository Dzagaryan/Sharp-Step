from concurrent.futures import ProcessPoolExecutor
import sys
from common import *
def lane(i):
    bind(i)
    assigned=specs()[:5]+specs()[30:45]
    for spec in assigned[i::4]:
        key=spec['clip_id']
        dst=HERE/'data'/key
        dst.mkdir(parents=True,exist_ok=True)
        cam=reference.Renderer(SRC/'motion'/(key+'.npz'),spec['scene_seed'],True)
        reference.area.HERE=SRC
        reference.area.correct(cam,key)
        cam.call=optics.fast_sharp()
        def right(t):
            p,r=cam.poses(t)
            return p-.10*r[:,:,1],r
        for start in (38,98):
            out=dst/f'{start}.npz'
            if out.exists():continue
            with np.load(SRC/'images'/key/f'{start}.npz') as left:
                centers=left['centers'][1:]
                old=HERE.parent/'stereo-restoration-pose/captures/dev'/key/f'{start}.npz'
                rows={f'raw_{l}_{ms}':[] for l,ms in LIGHTS};depth=[]
                for j,t in enumerate(centers):
                    p,r=cam.poses([t])
                    cam.paint(p[0],r[0]);depth.append(cam.depth.copy().astype('f4'))
                    for ms in (8,20):
                        rad=optics.integrated(cam,right,t,ms)
                        for light,dur in LIGHTS:
                            if dur!=ms:continue
                            sampler=optics.TileNoise(spec['seed']+1613393,light,'serial',pin=False)
                            sampler.prepare(start+j,ms)
                            arr=sampler.acquire(rad,start+j,ms)
                            sampler.close()
                            code=f'raw_{light}_{ms}'
                            rows[code].append(arr)
                            if j==0 and old.exists():
                                with np.load(old) as f:np.testing.assert_array_equal(f[code],arr)
                p,r=cam.poses(centers)
                tmp=out.with_suffix('.tmp.npz')
                np.savez(tmp,**{k:np.stack(v) for k,v in rows.items()},depth=np.stack(depth),reference_camera_xyz=p,reference_camera_rot=r,centers=centers)
                tmp.replace(out)
        print(key,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
