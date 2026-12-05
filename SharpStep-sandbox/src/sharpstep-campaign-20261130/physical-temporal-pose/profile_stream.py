import json,time
import cv2,numpy as np,torch
from modules import HERE,ev,write
from source_rgb import ride_info
from restored_inputs import sequence
from physical_stream import PhysicalStreamingRestorer

def main():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    sel=json.loads((HERE/'selection.json').read_text());light,mode=sel['light'],sel['head']
    d,_,rig,r,_=ride_info('calibration');w=d['gyro']@rig['axes'][0].T
    durations=[];maxdiff=[];absolute=0;count=0
    bank=ev.weights(841135,[mode]);net=PhysicalStreamingRestorer(mode,r['K'][0])
    for idx in [(0,0),(2,1),(4,2)]:
        with np.load(HERE/'frames/calibration'/f'{idx[0]}-{idx[1]}.npz') as z:raw=z['L'];ts=d['left_t'][z['l']]
        net=PhysicalStreamingRestorer(mode,r['K'][0])
        ref=sequence(raw,ts,d['imu_t'],w,r['K'][0],light,8,bank)[mode]
        for k,(p,t) in enumerate(zip(raw,ts)):
            a=np.searchsorted(d['imu_t'],t-.012,'left');b=np.searchsorted(d['imu_t'],t,'right')
            start=time.perf_counter_ns()
            out=net.process(p,t,light,8,d['imu_t'][a:b],w[a:b])
            elapsed=(time.perf_counter_ns()-start)*1e-6
            err=np.abs(out.astype(int)-ref[k].astype(int))
            maxdiff.append(int(err.max()));absolute+=int(err.sum());count+=err.size
            if k>=3:durations.append(elapsed)
    assert max(maxdiff)<=1 and absolute/count<.001
    write(HERE/'stream-validation.json',dict(physical_frames=len(maxdiff),after_warmup=len(durations),
        byte_max_difference=max(maxdiff),mean_absolute_difference=absolute/count,
        latency_ms_quantiles=np.quantile(durations,[0,.5,.95,1]).tolist(),threads=2,mode=mode))
if __name__=='__main__':main()
