from analyze_geometry import *
def gen(spec):
    key=spec['clip_id'];root=SRC
    dst=P/'train-stereo'/key;dst.mkdir(parents=True,exist_ok=True)
    cam=reference.Renderer(root/'motion'/(key+'.npz'),spec['scene_seed'],True)
    reference.area.HERE=root;reference.area.correct(cam,key);cam.call=optics.fast_sharp()
    def right(t):
        p,r=cam.poses(t);return p-.1*r[:,:,1],r
    for start in (38,98):
        target=dst/f'{start}.npz'
        if target.exists():continue
        old=H/'data'/key/f'{start}.npz'
        if old.exists():target.symlink_to(old);continue
        with np.load(root/'images'/key/f'{start}.npz') as left:ts=left['centers'][1:];original=left['sharp'][1]
        pos,rot=cam.poses(ts);right_bytes=[];depth=[]
        for j,t in enumerate(ts):
            if j==0:np.testing.assert_array_equal(original,reference.to_uint8(optics.integrated(cam,cam.poses,t,0)))
            cam.paint(pos[j],rot[j]);depth.append(cam.depth.copy().astype('f4'))
            rad=optics.integrated(cam,right,t,8)
            sampler=optics.TileNoise(spec['seed']+1613393,200,'serial',pin=False);sampler.prepare(start+j,8)
            right_bytes.append(sampler.acquire(rad,start+j,8));sampler.close()
        tmp=target.with_suffix('.tmp.npz')
        np.savez(tmp,raw_200_8=np.stack(right_bytes),depth=np.stack(depth),reference_camera_xyz=pos,reference_camera_rot=rot,centers=ts)
        tmp.replace(target)
if __name__=='__main__':
    bind(3)
    for s in specs()[:15]:
        gen(s);print(s['clip_id'],flush=True)
