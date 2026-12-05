"""Interleave two real CPU paths, then replay native 50 Hz actuation deadlines."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from gs_predict import HERE,PACKAGE
sys.path.insert(0,str(PACKAGE.parents[1]/'control_gs'))
from servo_motion import ServoMotion
from stream_restore_gs import FastGSDecoder


def quantile(v,p):return float(np.percentile(np.asarray(v),p))


def run():
    cv2.setNumThreads(1);per_seed={};all_lat={m:[] for m in ('S_joint','C_joint')};all_geom={m:[] for m in all_lat};clock_samples={}
    for clip in [f'{i:02d}' for i in range(41,51)]:
        with np.load(PACKAGE/'motion'/f'{clip}.npz') as raw, np.load(PACKAGE/'frames'/f'{clip}.npz') as imgs:
            stamps=raw['time_s'];imu=raw['imu'];joints=raw['joints'];forces=raw['contacts_n'];ct=raw['joint_target_issued_s'];ticks=raw['joint_target_applied_s'];body=raw['body_command_m_s_rad_s'];targets=raw['joint_target_issued_rad'];ctr=raw['reference_s'];images=imgs['blur_20ms']
        motion=ServoMotion();decoder=FastGSDecoder();geom={m:[] for m in all_lat};total={m:[] for m in all_lat};frames=[];j=c=0
        for i,center in enumerate(ctr):
            cutoff=center+.010
            while j<len(stamps) and stamps[j]<=cutoff+1e-12:
                motion.telemetry(stamps[j],imu[j,:3],imu[j,3:],joints[j,:12],joints[j,12:],forces[j]);j+=1
            while c<len(ct) and ct[c]<=cutoff+1e-12:
                motion.issued(ct[c],body[c],targets[c]);c+=1
            if not 9<=i<=144:continue
            frames.append(i)
            for mode in (('S_joint','C_joint') if i%2==0 else ('C_joint','S_joint')):
                start=time.perf_counter_ns();pose=motion.predict(center,cutoff,mode);end_geom=time.perf_counter_ns();out=decoder.restore(images[i],pose);end=time.perf_counter_ns()
                assert out.shape==(216,384,3)
                geom[mode].append((end_geom-start)/1e6);total[mode].append((end-start)/1e6)
        per_seed[clip]={m:{'geom_p95_ms':quantile(geom[m],95),'pose_and_decoder_p95_ms':quantile(total[m],95)} for m in total}
        for mode in total:all_lat[mode].extend(total[mode]);all_geom[mode].extend(geom[mode])
        for exposure in (5,20):
            for phase in (0,10):
                frame_end=np.array(frames)/30+(phase+exposure)*.001
                acted={m:ticks[np.searchsorted(ticks,frame_end+np.array(total[m])*.001-1e-12)] for m in total}
                clock_samples.setdefault(f'{exposure}ms/{phase}ms',[]).extend(1000*(acted['S_joint']-acted['C_joint']))
    timing={m:{'geom_p50_ms':quantile(all_geom[m],50),'geom_p95_ms':quantile(all_geom[m],95),
               'pose_and_decoder_p50_ms':quantile(all_lat[m],50),'pose_and_decoder_p95_ms':quantile(all_lat[m],95)} for m in all_lat}
    mapping={k:{'mean_ms':float(np.mean(v)),'p05_ms':quantile(v,5),'p95_ms':quantile(v,95),
                'fraction_S_earlier':float(np.mean(np.array(v)<-1e-8)),'fraction_C_earlier':float(np.mean(np.array(v)>1e-8))} for k,v in clock_samples.items()}
    report=dict(timing=timing,per_seed=per_seed,clock_replay=mapping,frames=1360,
                note='CPU measured on 1360 stored GS20 frames alternating S/C order. Exposure length and trigger phase used only for replaying native 50Hz action deadline. No optical readout, queue or motor transport measured.')
    (HERE/'immediate-clock.json').write_text(json.dumps(report,indent=2)+'\n');print(timing,mapping)

if __name__=='__main__':run()
