"""Wall-clock 30-Hz source with a one-pending-frame queue and measured causal inference."""
from collections import deque
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import threading
from time import perf_counter_ns, sleep

import cv2
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'control_gs'))
from restoration_gs import CORPUS,PREDICTIONS,RUN,load_network,restore_frame,rays
from stream_restore_gs import FastGSDecoder,ResidualWienerDecoder
from servo_motion import ServoMotion


class Replay:
    def __init__(self, key):
        self.motion=ServoMotion()
        self.sensor_pos,self.command_pos=0,0
        with np.load(CORPUS/'motion'/f'{key}.npz') as a:
            self.data={k:a[k] for k in ('time_s','imu','contacts_n','joints','body_command_issued_s','body_command_m_s_rad_s','joint_target_issued_rad','reference_s')}
        self.centers=self.data['reference_s']

    def predict(self,index,arm):
        z=self.data
        cutoff=self.centers[index]+.010
        end=z['time_s'].searchsorted(cutoff+1.e-12,side='right')
        for j in range(self.sensor_pos,end):
            self.motion.telemetry(z['time_s'][j],z['imu'][j,:3],z['imu'][j,3:],
                                  z['joints'][j,:12],z['joints'][j,12:],z['contacts_n'][j])
        self.sensor_pos=end
        if arm=='C_joint':
            end=z['body_command_issued_s'].searchsorted(cutoff+1.e-12,side='right')
            for j in range(self.command_pos,end):
                self.motion.issued(z['body_command_issued_s'][j],z['body_command_m_s_rad_s'][j],z['joint_target_issued_rad'][j])
            self.command_pos=end
        return self.motion.predict(self.centers[index],cutoff,arm)


def now(): return perf_counter_ns()/1e9


def run(name,arm,images,warmup,net,fast,wiener,grid,published=None):
    def restore(raw,index,pose):
        if published is not None:
            return published.apply(name, raw[index], pose)
        if name=='cnn':
            return restore_frame(raw,index,pose,grid,net)
        return (fast if name=='fast' else wiener).restore(raw[index],pose)
    calib=Replay('01')
    for i in range(30,35):
        obs=calib.predict(i,arm) if published is None else published.input('01',i,name)
        restore(warmup,i,obs)
    r=Replay('09')
    if published is None:
        with np.load(PREDICTIONS/'09.npz') as z:expected=z[arm]
    valid=[]
    drops=[]
    rows=[]
    arrival=[]
    available=deque()
    cond=threading.Condition()
    done=False
    beginning=now()+.050
    backlog_load=os.getloadavg()
    def acquire():
        nonlocal done
        for i in range(len(images)):
            target=beginning+i/30
            remaining=target-now()
            if remaining>0:sleep(remaining)
            stamp=now()
            with cond:
                if available:drops.append(available.popleft()[0])
                available.append((i,target,stamp))
                arrival.append((stamp-target)*1000)
                cond.notify()
        with cond:
            done=True
            cond.notify()
    producer=threading.Thread(target=acquire,name='30Hz-camera')
    producer.start()
    with torch.inference_mode():
        while True:
            with cond:
                cond.wait_for(lambda:available or done)
                if not available:break
                i,release,arrived=available.popleft()
            entered=now()
            pose=r.predict(i,arm) if published is None else published.input('09',i,name)
            tpred=now()
            result=restore(images,i,pose)
            ended=now()
            if published is None:valid.append(float(np.max(np.abs(expected[i]-pose))))
            rows.append({'id':i,'service_ms':1000*(ended-entered),'forecast_ms':1000*(tpred-entered),
                         'wait_after_rgb_arrived_ms':1000*(entered-arrived),
                         'age_from_center_ms':10+1000*(ended-release),'output_pixel_checksum':int(result[40:43,80:83].sum())})
    producer.join()
    assert len(rows)+len(drops)==len(images) and (not valid or max(valid)<2e-5)
    good=[row['age_from_center_ms']<=1000/30 for row in rows]
    def stats(values):return {f'p{q}':float(np.percentile(values,q)) for q in (50,95,99)}
    return {'decoder':name,'forecaster':arm,'scheduled':len(images),'dropped':len(drops),'dropped_ids':drops,
            'output':len(rows),'within_one_period_from_center':int(sum(good)),
            'fraction_all_scheduled_within_period':float(sum(good)/len(images)),'ready_width_ms':10,
            'source_release_jitter_ms':stats(arrival),'forecast_ms':stats([j['forecast_ms'] for j in rows]),
            'wait_after_rgb_arrived_ms':stats([j['wait_after_rgb_arrived_ms'] for j in rows]),
            'service_ms':stats([j['service_ms'] for j in rows]),'center_to_output_ms':stats([j['age_from_center_ms'] for j in rows]),
            'openset_offline_pose_max_difference':max(valid,default=0.),'host_load_before':backlog_load,'host_load_after':os.getloadavg(),'rows':rows}


if __name__=='__main__':
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    with np.load(CORPUS/'frames/09.npz') as d:imgs=d['blur_20ms']
    with np.load(CORPUS/'frames/01.npz') as d:warm=d['blur_20ms']
    net=load_network(RUN/'shared.pt');fast=FastGSDecoder();wiener=ResidualWienerDecoder();grid=rays()
    result={'scope':'Real 30Hz input release, latest pending semantics, all 150 source frames counted, CPU service includes causal telemetry ingestion and pose estimator, geometry, decoder and RGB output array. Excludes camera simulation, disk, controller tick and detector. Capture-ready to center offset fixed 10ms. One continuous run per arm on a shared workstation.',
            'device':'Intel Core i9-14900KF','gpu_usable':torch.cuda.is_available(),'os_release':os.uname().release,
            'cpu_affinity':sorted(os.sched_getaffinity(0)),'torch_threads':torch.get_num_threads(),'opencv_threads':cv2.getNumThreads(),
            'torch_version':torch.__version__, 'weights_sha256':{str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in
             [OUT/'fast-weights.npy',RUN/'shared.pt',OUT.parent/'north-star-motion-dev-v1/gs-residual-model.json']},'arms':[]}
    arms=[('fast','S_joint'),('cnn','C_joint'),('calibrated_wiener','S_joint'),
          ('calibrated_wiener','C_joint'),('cnn','S_joint'),('fast','C_joint')]
    for name,arm in arms:
        row=run(name,arm,imgs,warm,net,fast,wiener,grid)
        result['arms'].append(row)
        print(name,arm,row['dropped'],row['service_ms'],row['center_to_output_ms'],row['fraction_all_scheduled_within_period'],flush=True)
        path=OUT/'timing.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(path)
