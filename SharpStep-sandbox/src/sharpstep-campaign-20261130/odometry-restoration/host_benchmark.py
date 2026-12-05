"""Charge the actual one-core image path and fixed extra stereo input; robot deadlines are not inferred."""
import time
from restore import *
from kinematics import vel,ARM
MODES=('dis','gyro','stereo','stereo_dis','fixed')
def main():
    bind(0)
    cfg=read(HERE/'fk.json');param=np.array(cfg['params']);th=cfg['threshold_n'];depfix=read(HERE/'selected.json')['depth_m']
    l,ms=200,8
    with np.load(SRC/'images/0031/38.npz') as z:raw=z['raw_200_8'][-12:].copy();ts=z['centers'][1:]
    with np.load(HERE/'data/0031/38.npz') as z:rr=z['raw_200_8'].copy()
    with np.load(SRC/'motion/0031.npz') as z:
        a,_,_=streams(z,param,th);est=a.poses(ts);t=z['time_s'];w=z['imu'][:,:3].astype(float);jn=z['joints'].astype(float);force=z['contacts_n']
    # The streaming integration of six to seven native samples is timed independently.
    kin=[]
    from kinematics import DeadReckoning
    for _ in range(12):
        for j in range(1,12):
            idx=np.where((t>=ts[j-1]-.005)&(t<=ts[j]+.004))[0]
            tic=time.perf_counter_ns()
            v,_=vel(jn[idx,:12],jn[idx,12:],w[idx],force[idx],th,param)
            DeadReckoning(t[idx],w[idx],v).poses(ts[j-1:j+1])
            kin.append((time.perf_counter_ns()-tic)/1.e6)
    results={}
    for mode in MODES:
        timing=[]
        for rep in range(4):
            pl=[];gr=[];sd=[];pre=[]
            for j in range(12):
                tic=time.perf_counter_ns()
                left=photo(raw[j:j+1],l,ms)[0];gray=cv2.cvtColor(left,cv2.COLOR_RGB2GRAY)
                if mode.startswith('stereo'):
                    right=photo(rr[j:j+1],l,ms)[0];d,_=stereo(left,right,depfix);sd.append(d)
                pl.append(left);gr.append(gray)
                pre.append((time.perf_counter_ns()-tic)/1.e6)
            def mapping(j,k):
                if mode=='dis':return dis(gr[j],gr[k])
                m=project(est,j,k,sd[j] if mode.startswith('stereo') else depfix,rotate_only=mode=='gyro')
                return dis(gr[j],gr[k],m) if mode=='stereo_dis' else m
            _,_,per=produce(pl,l,mapping)
            if rep:
                timing.extend((np.array(per)+pre[1:]+(0. if mode=='dis' else np.median(kin))).tolist())
        results[mode]=dict(median_ms=np.median(timing),p95_ms=np.quantile(timing,.95),fraction_over_33_3_ms=np.mean(np.array(timing)>1000/30),samples_ms=timing)
    write(HERE/'host.json',dict(cpu=2,loaded_host=True,ordinary_hz=30,kin_median_ms=np.median(kin),kin_p95_ms=np.quantile(kin,.95),
             left_right_bytes=384*216*3,methods=results))
if __name__=='__main__':main()
