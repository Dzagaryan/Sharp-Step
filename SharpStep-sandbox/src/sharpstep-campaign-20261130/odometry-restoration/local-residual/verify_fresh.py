from pathlib import Path
import sys
import hashlib
from analyze_geometry import *
D=P/'independent'
def main():
    bind(0);checked=[];stages={}
    for s in read(D/'design.json')['clips']:
        key=s['clip_id'];out=read(D/'outcomes'/(key+'.json'))
        assert out['status']=='complete'
        m=read(D/'motion'/(key+'.json'))
        assert m['seed']==s['seed'] and m['scene_seed']==s['scene_seed']
        assert hashlib.sha256((D/'motion'/(key+'.npz')).read_bytes()).hexdigest()==out['motion_sha256']
        for start in (38,98):
            with np.load(D/'images'/key/f'{start}.npz') as raw,np.load(D/'stereo'/key/f'{start}.npz') as right:
                np.testing.assert_array_equal(raw['centers'][1:],right['centers'])
                if key=='0001' and start==38:first=raw['centers'][1:]
            r=read(D/'scores'/key/f'{start}.json')
            n=r['rows']['g']['n'];q=len(r['rows']['g']['ret'])
            assert all(v['n']==n and len(v['e'])==q for v in r['rows'].values())
            checked.append((key,start,q))
    # Check actual closed geometry, first/last photographed times, and both noisy cameras independently.
    s=read(D/'design.json')['clips'][0];m=D/'motion/0001.npz'
    cam=reference.Renderer(m,s['scene_seed'],True);scene=read(D/'geometry/0001.json')['scene']
    cam.bounds[:]=scene['bounds_min_m']+scene['bounds_max_m'];cam.boxes[:]=[o['min_m']+o['max_m'] for o in scene['objects']]
    cam.call=optics.fast_sharp()
    def right(t):
        p,r=cam.poses(t);return p-.1*r[:,:,1],r
    checks=0
    with np.load(D/'images/0001/38.npz') as left,np.load(D/'stereo/0001/38.npz') as rr:
        for j in (0,11):
            t=first[j]
            np.testing.assert_array_equal(reference.to_uint8(optics.integrated(cam,cam.poses,t,0)),left['sharp'][j+1])
            for photo,query,salt in ((left,cam.poses,613393),(rr,right,1613393)):
                rad=optics.integrated(cam,query,t,8)
                sampler=optics.TileNoise(s['seed']+salt,200,'serial',pin=False);sampler.prepare(38+j,8)
                obs=sampler.acquire(rad,38+j,8);sampler.close()
                np.testing.assert_array_equal(obs,photo['raw_200_8'][j]);checks+=1
    write(P/'verification.json',dict(trajectory_sha=30,complete_windows=len(checked),common_endpoint_id_counts=True,
        rerendered_noisy_views_bitwise=checks,rerendered_sharp_bitwise=2,photon_bytes=384*216*3))
if __name__=='__main__':main()
