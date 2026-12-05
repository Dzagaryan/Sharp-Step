from scorer_vo import *
from stereo_track import StereoVO,triangulated,inv,transform
from replay_stereo import replay
def check():
    cv2.setNumThreads(1);z,c=cal('short');net=StereoVO(c['K'][0],c['baseline'])
    rng=np.random.default_rng(411033);uv=rng.uniform([30,30],[450,335],(230,2));depth=rng.uniform(2,12,len(uv))
    d=net.K[0,0]*net.B/depth;x=triangulated(uv,d,net.K,net.B)
    errors=[]
    for step in (1,2,3,4):
        T=np.eye(4);T[:3,:3]=Rotation.from_rotvec(np.array([.01,-.02,.007])*step).as_matrix();T[:3,3]=step*np.array([.015,-.002,.08]);pts=transform(inv(T),x)@net.K.T
        got,ii,tag=net.pose(x,pts[:,:2]/pts[:,2:],np.zeros((364,480),'u1'),.05)
        assert tag=='ok' and len(ii)==len(uv);errors.append(float(np.max(abs(got-T))));net.T=got
    assert max(errors)<1e-6
    base=old.CACHE;live=list(replay(base/'short/img_left.mp4',base/'short/img_right.mp4',base/'calibration-channels/channels.npz',2.,5.))
    with np.load(D/'dev/short-2-30-raw-20-0.2-0.npz') as q:
        xyz=np.array([[v[k] for k in ('x','y','z')] for v in live]);delta=np.linalg.norm(xyz-q['T'][:len(live),:3,3],axis=1);assert delta.max()<2e-6,delta.max()
        quat=np.array([[v[k] for k in ('qx','qy','qz','qw')] for v in live]);ang=np.rad2deg((Rotation.from_quat(quat).inv()*Rotation.from_matrix(q['T'][:len(live),:3,:3])).magnitude());assert ang.max()<1e-6
        ts=q['ts'];ref=read_lidar(ts);R=gyro_traj('short',ts,False);j=np.arange(0,len(ts)-20,20);a=R[j].transpose(0,2,1)@R[j+20];b=ref[j,:3,:3].transpose(0,2,1)@ref[j+20,:3,:3]
        normal=np.rad2deg(Rotation.from_matrix(a.transpose(0,2,1)@b).magnitude());wrong=np.rad2deg(Rotation.from_matrix(a@b).magnitude())
    rgb=np.load(D/'images/short-2-30/left.npy',mmap_mode='r')[::100].astype('i2');chrom=np.maximum(rgb.max(3)-rgb.min(3),0)
    write(D/'checks.json',dict(synthetic_metric_se3_max_abs=float(max(errors)),three_second_direct_replay_frames=len(live),camera_baseline_m=c['baseline'],full_K=c['K'][0].tolist(),
             one_second_gyro_vs_lio_angle_deg=float(normal.mean()),opposite_direction_gyro_vs_lio_angle_deg=float(wrong.mean()),direct_replay_max_center_error_m=float(max(delta)),direct_replay_max_rotation_error_deg=float(max(ang)),cpu_native_decode_plus_update_median_ms=float(np.median([v['decode_and_update_ms'] for v in live])),cpu_native_decode_plus_update_p95_ms=float(np.percentile([v['decode_and_update_ms'] for v in live],95)),short_isp_mean_chroma_span=float(chrom.mean()),short_isp_equal_rgb_fraction=float(np.mean(chrom==0))))
if __name__=='__main__':check()
