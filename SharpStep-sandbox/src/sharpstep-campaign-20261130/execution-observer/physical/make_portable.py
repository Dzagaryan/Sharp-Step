from pathlib import Path
import ast,shutil,hashlib,tarfile,io,json,gzip
D=Path(__file__).parent.resolve()
LEGACY=D.parents[1]/'physical-twist-forecast'
def extract(f,names):
    s=f.read_text();return '\n\n'.join(ast.get_source_segment(s,v) for v in ast.parse(s).body if getattr(v,'name','') in names)+'\n'
def make():
    m=D/'portable';m.mkdir(exist_ok=True)
    s='''"""One frozen predictor. Inputs use published times as an arrival proxy with a fixed sensor guard."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
CUTOFFS=(5,10,20,40,60)
'''
    s+=extract(LEGACY/'signals.py',{'history'})
    s+=extract(D/'data.py',{'camera_velocity','propagate','inputs'})
    s+=extract(D/'study.py',{'content','features','pred','getmodel'})
    s+='''
class Predictor:
    def __init__(self, path=None):
        with np.load(path or Path(__file__).with_name('observer.npz'),allow_pickle=False) as z:
            self.bank=dict(z)
    def predict(self,sensors,published_s,cutoff_ms,previous_command,published_command):
        if cutoff_ms not in CUTOFFS:raise ValueError('unsupported event-relative cutoff')
        t=np.atleast_1d(np.asarray(published_s,dtype='f8'))
        prev=np.asarray(previous_command,'f8').reshape(-1,3)
        new=np.asarray(published_command,'f8').reshape(-1,3)
        if len(prev)!=len(t) or new.shape!=prev.shape or not np.isfinite(np.r_[t,prev.ravel(),new.ravel()]).all():
            raise ValueError('expected one finite timestamp and two three-axis command vectors per event')
        raw=dict(sensors)
        for tname,rname in [('it','irx'),('st','srx')]:
            stamps=np.asarray(raw[tname]);available=np.asarray(raw[rname])
            if not len(stamps) or not np.isfinite(np.c_[stamps,available]).all() or (np.diff(available)<0).any() or (available<stamps-1e-8).any():
                raise ValueError('invalid sensor delivery or capture clock')
        if not isinstance(raw['basefromcam'],R):
            raw['basefromcam']=R.from_matrix(raw['basefromcam'])
        xx,eligible=inputs(raw,t,prev,new,prev,cutoff_ms)
        p={**xx,'old':prev,'u':new,'older':prev}
        payload={}
        for arm in ('sensor','current'):
            values=pred(p,arm,getmodel(self.bank,cutoff_ms,arm));values[~eligible]=np.nan;payload[arm]=values
        payload['integrated']=xx['integrated'].astype('f8');payload['integrated'][~eligible]=np.nan
        payload['eligible']=eligible
        return payload
'''
    (m/'predictor.py').write_text(s);shutil.copyfile(D/'observer.npz',m/'observer.npz')
    (m/'README.md').write_text("""# Causal STIM/TSIF-referenced camera-motion predictor

Python 3, NumPy and SciPy. Import Predictor from predictor.py, construct it once, and call predict(sensors, published_s, cutoff_ms, previous_command, published_command). Inputs may be a batch. Both commands contain body vx,vy (m/s) and yaw rate (rad/s). Cutoffs 5/10/20/40/60 ms relative to publication have a shared target from −20 to +80 ms. The output is translation in metres followed by a rotation vector in radians in the starting FLU camera frame. Eligible indicates adequate history. Sensor and current refer to the matched no-new-number and new-number heads.

The sensors dictionary contains it/irx capture/available times for stock IMU, iv with six body-FLU angular-velocity and acceleration channels; st/srx timestamps for state; v and w with 3 TSIF body-linear and body-angular velocities; prop columns in archive order with 12 joint positions, 12 joint velocities, 12 foot wrench-force axes, four closed-state and four slipping-state indicators; lever is camera centre in body coordinates, basefromcam is the 3×3 camera-FLU-to-body rotation matrix, age_imu=0.012, age_state=0.025. Each vector of timestamps is in seconds on the same origin as published_s. Recorded published timestamps act as availability proxies under the 5-ms guard. Neither STIM nor future pose enters this interface. The old message is the preceding packet within 200 ms. Operator-command association does not identify arbitration, arrival at actuators or actuation time. Outputs are geometric motion of the camera; projected rays are synthetic evaluation landmarks.
""")
    files={p.name:p.read_bytes() for p in (m/'README.md',m/'observer.npz',m/'predictor.py')}
    files['SHA256SUMS']=''.join(f'{hashlib.sha256(v).hexdigest()}  {k}\n' for k,v in sorted(files.items())).encode()
    with (D/'physical-command-predictor.tar.gz').open('wb') as f,gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as gz,tarfile.open(mode='w',fileobj=gz) as a:
        for name,val in files.items():
            ti=tarfile.TarInfo(name);ti.size=len(val);ti.mtime=0;a.addfile(ti,io.BytesIO(val))
if __name__=='__main__':make()
