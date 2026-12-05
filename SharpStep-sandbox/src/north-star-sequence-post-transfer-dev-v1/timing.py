"""Alternating direct RAW-to-final-RGB calls with identical, precommitted PRE maps."""
import argparse
import os
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter_ns
from unittest.mock import patch

from evaluate import NATIVE, PROJECT, RUNS, BASE, read, write, observations, sha
from recursive import RecursivePhoton
import cv2
import numpy as np
sys.path[:0]=[str(RUNS/'north-star-readout-bench-v1'),str(RUNS/'north-star-sustained-factorial-v1')]
from optimized import filter_rgb_exact
import photon_servo
from photon_servo import PhotonServo
from servo_motion import ServoMotion
with patch.object(os, 'sched_setaffinity', lambda *_: None):
    from replay import make_maps
photon_servo.filter_rgb = filter_rgb_exact

def time_route(path, score):
    raw, native, allow, _, _ = observations(path)
    frames=read(path/'vision/photon-stages.json')['frames']
    receipts={x['frame_id']:x for x in read(path/'vision/async-delivery.json')}
    rows=[]
    with np.load(path/'physics/trajectory.npz') as z:
        t,imu,j,feet=[z[k] if k=='time_s' else z[k][0] for k in ('time_s','imu','joints','contacts_n')]
    design=read(NATIVE.parent/'design.json')
    spec=next(x for x in design['clips'] if path.name.startswith(x['clip_id']+'-'))
    history=RecursivePhoton()
    sensors=ServoMotion()
    last=0
    with tempfile.TemporaryDirectory() as tmp:
        decoder=PhotonServo(Path(tmp),spec['scene_seed'],'sensor',90,capture='fixed8',restoration='photon_s',light=1000)
        for index, f in enumerate(range(30,48)):
            c=(f+.5)/30
            lock=np.floor((c-.020)*200+1e-8)/200
            while last<len(t) and t[last]<=lock+1e-10:
                sensors.telemetry(t[last],imu[last,:3],imu[last,3:],j[last,:12],j[last,12:],feet[last])
                last+=1
            pose=sensors.predict(c,lock,'S_joint')
            maps=make_maps(decoder,pose,8)
            decoder.plan[f]={'exposure_ms':8}
            job={'index':f,'raw':raw[index]}
            base=None
            candidate=None
            costs={}
            for method in (('base','warm') if f%2==0 else ('warm','base')):
                decoder.maps[f]=maps
                tick=perf_counter_ns()
                current=decoder.restored_image(job,None)
                if method=='warm':
                    transfer_start=perf_counter_ns()
                    candidate=history.restore(current,allow[index])
                else:
                    base=current
                end=perf_counter_ns()
                costs[method]=(end-tick)*1e-6
                if method=='warm':
                    costs['transfer']=(end-transfer_start)*1e-6
            assert np.array_equal(base,native[index])
            if f<36:
                continue
            assert sha(candidate)==score['scores']['warm']['frames_sha'][f-36]
            old=frames[f]
            ack=receipts[f]
            detector_ms=(ack['wall_detection_done']-ack['wall_completed'])*1000
            slack_ms=(ack['wall_first_poll']-old['wall_noisy_ready'])*1000-detector_ms
            rows.append(dict(name=path.name,frame=f,**costs,detector=detector_ms,
                native_post=(old['wall_enhanced_ready']-old['wall_noisy_ready'])*1000,
                raw_to_old_poll_less_detector=slack_ms,fit_at_old_poll=costs['warm']<=slack_ms,
                base_fit=costs['base']<=slack_ms))
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scores', type=Path); parser.add_argument('output', type=Path)
    parser.add_argument('--cpu',type=int,default=31)
    args=parser.parse_args()
    os.sched_setaffinity(0,{args.cpu});cv2.setNumThreads(1)
    records=[]
    names=sorted(p.stem for p in BASE.glob('*.json'))
    assert len(names)==36
    for name in names:
        records.extend(time_route(NATIVE/name,read(args.scores/(name+'.json'))))
    summ={}
    for k in ('base','warm','transfer','native_post','raw_to_old_poll_less_detector','detector'):
        x=[a[k] for a in records];summ[k]=dict(zip(('p50','p95','max'),[float(np.median(x)),float(np.percentile(x,95)),float(np.max(x))]))
    diffs=[a['warm']-a['base'] for a in records]
    summ['paired_added_p95_ms']=float(np.percentile(diffs,95))
    summ['fit_at_old_poll']=sum(r['fit_at_old_poll'] for r in records)
    summ['base_fit_at_old_poll']=sum(r['base_fit'] for r in records)
    summ['fit_frame_period']=sum(r['warm']<=1000/30 for r in records)
    cpuinfo=Path('/proc/cpuinfo').read_text().split('model name',1)[-1].splitlines()[0].strip(': \t')
    write(args.output,dict(cpu=args.cpu,cpu_name=cpuinfo,opencv=cv2.__version__,numpy=np.__version__,platform=platform.platform(),
          threads=cv2.getNumThreads(),n=len(records),summary=summ,rows=records))
