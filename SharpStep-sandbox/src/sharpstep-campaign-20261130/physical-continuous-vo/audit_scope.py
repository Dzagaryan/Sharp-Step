from scorer_vo import *
import hashlib,subprocess
from scipy import stats
def main():
    old_src=read(PREV/'sources.json');out={}
    for ride,a,b in [('short',31,111),('long',404,524)]:
        z,c=cal(ride);folder=D/'images'/label(ride,a,b);schedule0=read(folder/'schedule.json');ts=np.array(schedule0['times']);off=np.array(schedule0['offset_ms'])
        cams={}
        for side in ('left','right'):
            p=old.CACHE/ride/f'img_{side}.mp4'
            with open(p,'rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
            assert digest==old_src[ride][side]['sha256']
            p_id=np.array(schedule0[side]);cams[side]=dict(sha256=digest,first_id=int(p_id[0]),last_id=int(p_id[-1]),native_index_steps_counts=dict(zip(map(str,np.unique(np.diff(p_id))),map(int,np.unique(np.diff(p_id),return_counts=True)[1]))))
        gyro=gyro_traj(ride,ts,False);raw=np.load(D/'test'/f'{ride}-{a}-{b}-raw-20-0.2-0.npz')['T']
        arr=raw[:,:3,:3]
        def ang(R):return np.rad2deg(Rotation.from_matrix(R).magnitude())
        starts=np.arange(0,len(ts)-20,20);est=arr[starts].transpose(0,2,1)@arr[starts+20];measure=gyro[starts].transpose(0,2,1)@gyro[starts+20]
        correct=float(np.mean(ang(est.transpose(0,2,1)@measure)));opposite=float(np.mean(ang(est.transpose(0,2,1)@measure.transpose(0,2,1))))
        mount=[]
        for axis in range(3):
            for deg in (-2.,2.):
                q=Rotation.from_rotvec(np.eye(3)[axis]*np.deg2rad(deg)).as_matrix()
                v=np.mean(ang(est.transpose(0,2,1)@(q@measure@q.T)));mount.append(float(v))
        audit=dict(cameras=cams,selected=len(ts),second_eye_after_left_fraction=float(np.mean(off>0)),offset_ms_range=[float(off.min()),float(off.max())],stereo_eligible=int(np.sum(abs(off)<=2)),
          source_dt_ms_p50_p99=(1e3*np.quantile(np.diff(ts),[.5,.99])).tolist(),gyro_sign_1s_deg=[correct,opposite],gyro_extrinsic2deg_1s_error_range=[min(mount),max(mount)])
        if ride=='short':
            li=read_lidar(ts);hi=read_lidar(ts,'hf_odom')
            def dist(T):return float(np.linalg.norm(np.diff(T[:,:3,3],axis=0),axis=1).sum())
            audit['short_source_lengths_by_spacing_s']={str(float(step/20)):[dist(q[::step]) for q in (raw,li,hi)] for step in (1,2,5,10,20,40)}
            audit['relative_reference_end_difference_m']=float(np.linalg.norm(hi[-1,:3,3]-li[-1,:3,3]))
            audit['short_zero_start_reference_end_norm_m']=float(np.linalg.norm(li[-1,:3,3]))
        out[ride]=audit
    inputs=read(D/'checks.json');req=['short-2-30','short-31-111','long-404-524'];photos={}
    for n in req:
        cfg=read(D/'images'/n/'post-times.json');ms=np.array([v['ms'] for v in cfg['lanes']]);photos[n]=dict(weight_sha256=cfg['weights_sha256'],per_eye_per_frame_ms_median_across_lanes=np.median(ms,axis=0).tolist())
    out['photo_timings']=photos;out['calibration_arrays_identical']=all(np.array_equal(cal('short')[0][k],cal('long')[0][k]) for k in ('left_intrinsics','right_intrinsics','right_to_left','left_dist','right_dist'))
    out['cpu']=subprocess.check_output(['lscpu'],text=True).split('Model name:')[1].splitlines()[0].strip();write(D/'scope-audit.json',out)
if __name__=='__main__':main()
