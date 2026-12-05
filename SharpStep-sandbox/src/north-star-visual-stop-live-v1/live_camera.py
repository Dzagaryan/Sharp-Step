"""Asynchronous registered optical exposures and actual colour decisions, with isolated per-arm pose hints."""
from concurrent.futures import TimeoutError
from pathlib import Path
import json
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
STAND=RUNS.parent
WALL=RUNS/'north-star-wall-clock-v1'
NATIVE=RUNS/'north-star-visual-stop-dev-v1'
COMMAND=RUNS/'north-star-command-live-dev-v1'
sys.path[:0]=[str(STAND/'control_gs'),str(WALL),str(COMMAND),str(NATIVE)]
from tile_photon_launcher import TilePhoton,photon_paced
from heads import LiveHead,save_ingress
import photon_servo
from lamp_detector import detect
from live_optics import LiveLamp
from render import to_uint8
from native import sha

class LiveCamera(TilePhoton):
    def __init__(self,output,seed,arm,switch):
        photon_servo.PhotonServo=LiveHead
        super().__init__(output,seed,102,6,24,3.,'motion_'+arm.lower(),'photon_'+arm.lower(),1000)
        self.photon.choose=lambda cutoff:(8,'common-fixed-native-lamp')
        self.lamp=LiveLamp(seed,'stop',switch)
        self.camera=self.lamp.view_at(0)
        self.stamps=[];self.poll_groups={};self.live_rows=[];self.first_stop=None
        self.done_by_tick={};self.next_poll=0;self.wait_log=[]
        self.capture_close={};self.drain_late=False

    def telemetry(self,t,*data):
        if self.photon.arm in ['S','C']:self.photon.telemetry(t,*data)

    def issued(self,t,body,target):
        if self.photon.arm=='B':self.photon.ingest_body(t,body)
        elif self.photon.arm in ('A','C'):self.photon.ingest_motors(t,body,target)

    def finish_frame(self,groups,i,c,acc,pose,closed):
        for fut in groups:fut.result()
        linear=acc/self.subframes
        start=time.monotonic()
        raw=self.photon.camera_output(linear,i);raw_ready=time.monotonic()
        enhanced=self.photon.restored_image({'index':i,'center':c,'raw':raw,'cutoff':c+.004},None);enh_ready=time.monotonic()
        detected=detect(enhanced);det_ready=time.monotonic()
        self.noisy.append(raw);self.enhanced.append(enhanced)
        return (dict(frame_id=i,center_s=c,open_s=c-.004,close_s=c+.004,complete_native_s=closed,
                    linear_ready_wall_monotonic_s=start,raw_ready_wall_monotonic_s=raw_ready,
                    enhanced_ready_wall_monotonic_s=enh_ready,decision_wall_monotonic_s=det_ready,
                    raw_sha=sha(raw),enhanced_sha=sha(enhanced),clean_sha=sha(to_uint8(linear)),
                    first_delivered_native_s=None,poll_native_s=None,poll_wall_s=None,ack_native_s=None,ack_wall_s=None,
                    ack_actor_sha256=None,first_stop_action=False,**detected),pose)

    def drain_live(self,t):
        while self.ready_frames and self.ready_frames[0].done():
            row,pose=self.ready_frames.popleft().result()
            assert row['frame_id']==len(self.live_rows)
            row['first_delivered_native_s']=t;row['first_delivered_wall_s']=time.monotonic()
            self.live_rows.append(row);self.origins.append(pose[0]);self.orientations.append(pose[1])

    def sample(self,t,position,quat,gyro):
        # Optical poses reach only the renderer. No gyro is forwarded to the optical predictor here.
        self.poses.append((t,position,quat));self.drain_live(t)
        n=len(self.photon.plan);clock=time.monotonic();self.photon.prepare_exposures(t);after=time.monotonic()
        for i in range(n,len(self.photon.plan)):
            plan=self.photon.plan[i];assert self.photon.exposure_ms(i)==8
            self.programmed[i]=dict(native_lock_s=plan['lock_s'],native_called_s=t,host_prepare_s=clock,
                         host_maps_ready_s=after,ms=8,selection=plan['selection'])
        i=self.captured
        if i>=102 or i not in self.photon.plan:return
        c=self.photon.plan[i]['center_s'];times=c+((np.arange(24)+.5)/24-.5)*.008
        available=int(np.searchsorted(times,t+1e-10,side='right'))
        if not available:return
        clocks=np.array([v[0] for v in self.poses]);pos=np.stack([v[1] for v in self.poses]);q=np.stack([v[2] for v in self.poses])[:,[1,2,3,0]]
        mid=self.center_pose is None and t>=c-1e-10
        interval=times[self.partial:available];query=np.r_[interval,c] if mid else interval
        if len(query):
            assert min(query)>=clocks[0]-1e-9 and max(query)<=clocks[-1]+1e-9
            centers=np.stack([np.interp(query,clocks,axis) for axis in pos.T],axis=-1)
            rots=Slerp(clocks,Rotation.from_quat(q))(np.clip(query,clocks[0],clocks[-1])).as_matrix()
            if mid:self.center_pose=(centers[-1],rots[-1]);centers,rots=centers[:-1],rots[:-1]
            if self.early_sum is None:self.early_sum=np.zeros_like(self.camera.linear,dtype=np.float64)
            jobs=[self.pool.submit(self.lamp.paint_one,float(s),p,r) for s,p,r in zip(interval,centers,rots,strict=True)]
            if jobs:self.waiting.append(self.finisher.submit(self.add_group,self.early_sum,jobs))
        self.partial=available
        if t>=c+.004-1e-9:
            assert self.partial==24 and self.center_pose is not None
            self.ready_frames.append(self.finisher.submit(self.finish_frame,self.waiting,i,c,self.early_sum,self.center_pose,t))
            self.capture_close[i]=t
            self.captured+=1;self.partial=0;self.center_pose=None;self.waiting=[];self.early_sum=None

    def poll(self,t):
        self.drain_live(t)
        if self.ready_frames and self.next_poll==len(self.live_rows):
            start=time.monotonic()
            try:self.ready_frames[0].result(timeout=.003)
            except TimeoutError:pass
            self.wait_log.append([t,1000*(time.monotonic()-start)]);self.drain_live(t)
        ids=[]
        for i in range(self.next_poll,len(self.live_rows)):
            row=self.live_rows[i];row['poll_native_s']=t;row['poll_wall_s']=time.monotonic();ids.append(i)
            if row['decision']=='stop' and self.first_stop is None:
                keys=['frame_id','center_s','complete_native_s','raw_ready_wall_monotonic_s','enhanced_ready_wall_monotonic_s','decision_wall_monotonic_s']
                self.first_stop={k:row[k] for k in keys}
        self.next_poll=len(self.live_rows);self.poll_groups[round(t*50)]=ids

    def ack(self,t,stamp,raw,frame,body):
        for i in self.poll_groups.get(round(t*50),[]):
            row=self.live_rows[i];row.update(ack_native_s=t,ack_wall_s=stamp,ack_actor_sha256=sha(raw),first_stop_action=(i==frame),ack_forward_m_s=float(body[0]))
            assert row['poll_wall_s']<=stamp

    def finish(self):
        self.pool.shutdown();self.finisher.shutdown();self.tile_noise.close()
        self.drain_live(None)
        assert len(self.live_rows)==len(self.noisy)==len(self.enhanced)==102
        np.savez(self.output/'camera.npz',raw_rgb=np.stack(self.noisy),enhanced_rgb=np.stack(self.enhanced))
        np.savez(self.output/'centers.npz',position_m=self.origins,rotation=self.orientations,frame_id=np.arange(102))
        doc=dict(schema='paced-live-STOP-wall-v1',frame_count=102,seed=self.seed,frames=self.live_rows,
             first_stop=self.first_stop,grace_calls=self.wait_log,preparations=self.programmed,
             source_sha256=self.photon.source_sha256)
        (self.output/'camera.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
        save_ingress(self.photon,self.output)
