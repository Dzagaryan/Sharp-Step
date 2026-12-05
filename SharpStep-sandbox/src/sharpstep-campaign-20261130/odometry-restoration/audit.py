"""Verify FK transfer, estimated-pose causality, stereo sign and original DIS outputs."""
from restore import project,produce,photo,dis,stereo
from kinematics import *
from filters import build
def audit():
    bind(0)
    cfg=read(HERE/'fk.json');param=np.array(cfg['params']);th=cfg['threshold_n']
    rows=[check(s,param,th) for s in specs()[30:45]]
    maxdiff=0.;stereo_match=[];alignment=[]
    for spec in specs()[30:45]:
        key=spec['clip_id']
        with np.load(SRC/'motion'/(key+'.npz')) as z:
            fields=('imu_measured_s','imu_available_s','proprioception_measured_s','proprioception_available_s',
                    'joints','imu','contacts_n','body_command_available_s','body_command_m_s_rad_s')
            original={k:z[k] for k in fields}
            a,b,_=streams(original,param,th)
            # Explicitly physically omit all future data from both gyro and joint and command containers.
            for c in (1.285,3.535):
                mask=original['imu_available_s']<=c
                cmd=original['body_command_available_s']<=c
                past={k:v[cmd if k.startswith('body_command') else mask] for k,v in original.items()}
                aa,bb,_=streams(past,param,th)
                ts=np.array([c-.004-1/30,c-.004])
                for large,small in ((a,aa),(b,bb)):
                    for u,v in zip(large.poses(ts),small.poses(ts)):
                        maxdiff=max(maxdiff,float(np.max(abs(u-v))))
        for start in (38,98):
            with np.load(HERE/'data'/key/f'{start}.npz') as r, np.load(BASE/'stereo-restoration-pose/captures/dev'/key/f'{start}.npz') as right0,np.load(SRC/'images'/key/f'{start}.npz') as left:
                for l,ms in LIGHTS:
                    field=f'raw_{l}_{ms}';np.testing.assert_array_equal(r[field][0],right0[field]);stereo_match.append(1)
                # Reproject archived natural anchors by the independently implemented warp.
                truth=left['truth'];depth=r['depth'];ref=(r['reference_camera_xyz'],r['reference_camera_rot'])
                for j in range(1,len(truth)):
                    m=project(ref,j,j-1,depth[j])
                    uv=truth[j].astype('f4')[:,None,:]
                    candidate=cv2.remap(m,uv,None,cv2.INTER_LINEAR).reshape(-1,2)
                    delta=np.linalg.norm(candidate-truth[j-1],axis=1);alignment.extend(delta.tolist())
    np.testing.assert_equal(maxdiff,0.)
    with np.load(SRC/'images/0031/38.npz') as z:
        frames=photo(z['raw_200_8'][-12:],200,8)
    gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in frames]
    vid,_,_=produce(frames,200,lambda j,k:dis(gray[j],gray[k]))
    former=build(frames,200)['four']
    diff=np.abs(np.array(former,dtype=int)-np.array(vid)).ravel()
    rng=np.random.default_rng(20261230);a=rng.integers(0,255,(216,384,3),dtype='u1')
    b=np.roll(a,-8,axis=1)
    d,valid=stereo(a,b,4.)
    region=d[:,80:-32];np.testing.assert_allclose(np.median(region),27.6/8,atol=.02)
    write(HERE/'verification.json',dict(heldout=rows,max_future_removal_difference=maxdiff,
        prior_right_bitwise_equal=len(stereo_match),prior_dis_max_code=int(diff.max()),prior_dis_changed_fraction=float((diff!=0).mean()),
        anchor_forward_inverse_map_median_px=np.median(alignment),anchor_forward_inverse_map_p95_px=np.quantile(alignment,.95),
        synthetic_stereo_median_m=np.median(region),synthetic_stereo_true_m=27.6/8))
if __name__=='__main__':audit()
