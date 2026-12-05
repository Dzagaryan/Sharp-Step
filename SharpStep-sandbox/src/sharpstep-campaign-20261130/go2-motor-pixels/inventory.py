from pathlib import Path
import h5py,json,hashlib,numpy as np
H=Path(__file__).resolve().parent;P=H.parents[2];C=P/'cache/octosense'
def hsh(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stats(t):return dict(n=len(t),t_first=float(t[0]),t_last=float(t[-1]),interval_p05_p50_p95_ms=(np.quantile(np.diff(t),[.05,.5,.95])*1000).tolist(),nonpositive=int((np.diff(t)<=0).sum()))
def main():
    conf=json.loads((P/'octosense_replay_protocol.json').read_text());o={'provider':'https://huggingface.co/datasets/anthonytec2/OctoSense#additional-platforms--boat--unitree','revision':conf['revision']}
    for ride,split in [('short','calibration'),('long','holdout')]:
        p=C/ride/'data.h5';zfile=C/(split+'-channels')/'channels.npz'
        with np.load(zfile) as z:
            fields=list(z.files);left=z['left_t'];state=z['low_t'];gyro=z['imu_t'];generic=z['command_t']
        a=dict(video_ids=conf[split]['sequence'],expected_sha=conf[split]['data_h5_sha256'],cache_exists=p.is_file(),sidecar_fields=fields,sidecar_sha=hsh(zfile),stereo=stats(left),measured_state=stats(state),vectornav=stats(gyro),sidecar_other_command=stats(generic),official_source=conf['source']+'/resolve/'+conf['revision']+'/unitree/sess1/'+conf[split]['sequence']+'/data.h5')
        if p.is_file():
            assert hsh(p)==a['expected_sha']
            with h5py.File(p) as f:
                g=f['robot/low_cmd'];t=g['t'][:];q=g['motor_q'][:];obs=f['robot/low_state/motor_q'][:,:12];st=f['robot/low_state/t'][:]
                change=np.r_[False,np.any(np.diff(q[:,:12],axis=0)!=0,axis=1)];in_cam=(t>=left[0])&(t<=left[-1])
                a.update(groups=list(f['robot']),command_fields=list(g),cmd=stats(t),cmd_changes=stats(t[change]),cmd_shape=list(q.shape),command_count_over_camera=int(in_cam.sum()),change_count_over_camera=int((in_cam&change).sum()),first12_dynamic=np.ptp(q[in_cam,:12],axis=0).tolist(),rest_dynamic=np.ptp(q[in_cam,12:],axis=0).tolist(),low_camera_finite=bool(np.isfinite(q[in_cam,:12]).all()),abs_cmd_measured_p50=np.median(abs(q[in_cam,:12]-obs[(np.searchsorted(st,t[in_cam],'right')-1).clip(0,len(st)-1)]),axis=0).tolist(),motor_kp_range=np.quantile(g['motor_kp'][:][in_cam,:12],[.1,.5,.9]).tolist(),motor_kd_range=np.quantile(g['motor_kd'][:][in_cam,:12],[.1,.5,.9]).tolist(),cmd_measured_shared_samples=int(np.intersect1d(t,st).size))
        o[ride]=a
    (H/'inventory.json').write_text(json.dumps(o,indent=1)+'\n')
if __name__=='__main__':main()
