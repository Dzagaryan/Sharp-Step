"""Pass an immutable, complete classified RGB at a precisely bracketed Future publication boundary."""
from concurrent.futures import Future
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import live_camera
from mixture import MixtureDetector
from live_optics import LiveLamp
from native import sha
from render import to_uint8

@dataclass(frozen=True,slots=True)
class ClassifiedRGB:
    frame_id:int
    center_s:float
    complete_native_s:float
    raw:bytes
    enhanced:bytes
    classification:tuple
    # The classifier receives immutable bytes. Source clocks are immutable metadata.
    linear_wall:float
    raw_wall:float
    enhanced_wall:float
    classified_wall:float


class PublicationCamera(live_camera.LiveCamera):
    def __init__(self,output,seed,arm,switch):
        self.assignment=arm
        material="go" if arm.endswith("go") else "stop"
        live_camera.LiveLamp=lambda seed,unused,switch:LiveLamp(seed,material,switch)
        super().__init__(output,seed,"S",switch)
        assert self.photon.arm=="S"
        self.classify=MixtureDetector()
        self.audit_first=arm.startswith("audit")
        self.publish_records={};self.packets={};self.poll_packets={};self.motor_copy={};self.poll_trace=[]
        self.complete_jobs=[]

    def capture_done(self,groups,i,c,acc,pose,closed,promise):
        try:
            for f in groups:f.result()
            linear=acc/self.subframes
            linear.flags.writeable=False
            start=time.monotonic()
            raw=self.photon.camera_output(linear,i);raw_ready=time.monotonic()
            enhanced=self.photon.restored_image(dict(index=i,center=c,raw=raw,cutoff=c+.004),None)
            enh_ready=time.monotonic()
            rb=raw.tobytes();eb=enhanced.tobytes()
            frozen_rgb=np.frombuffer(eb,dtype=np.uint8).reshape(216,384,3)
            assert not frozen_rgb.flags.writeable
            result=self.classify(frozen_rgb);decided=time.monotonic()
            packet=ClassifiedRGB(i,c,closed,rb,eb,tuple(sorted(result.items())),start,raw_ready,enh_ready,decided)
            ready=time.monotonic()
            def audit():
                audit_begin=time.monotonic()
                raw_sha=sha(np.frombuffer(packet.raw,np.uint8));enhanced_sha=sha(np.frombuffer(packet.enhanced,np.uint8));clean_sha=sha(to_uint8(linear))
                audit_end=time.monotonic()
                return dict(raw_sha=raw_sha,enhanced_sha=enhanced_sha,clean_sha=clean_sha,audit_start_wall_s=audit_begin,audit_end_wall_s=audit_end)
            if self.audit_first:info=audit()
            before=time.monotonic()
            promise.set_result((packet,pose))
            after=time.monotonic()
            if not self.audit_first:info=audit()
            self.publish_records[i]=dict(**info,payload_ready_wall_s=ready,publish_before_wall_s=before,publish_after_wall_s=after)
        except BaseException as exc:
            if not promise.done():promise.set_exception(exc)
            raise

    def schedule(self,i,c,t):
        ready=Future()
        job=self.finisher.submit(self.capture_done,self.waiting,i,c,self.early_sum,self.center_pose,t,ready)
        self.complete_jobs.append(job)
        return ready

    def drain_live(self,t):
        while self.ready_frames and self.ready_frames[0].done():
            packet,pose=self.ready_frames.popleft().result()
            received=time.monotonic();i=packet.frame_id;c=packet.center_s
            assert i==len(self.live_rows)
            row=dict(frame_id=i,center_s=c,open_s=c-.004,close_s=c+.004,complete_native_s=packet.complete_native_s,
               linear_ready_wall_monotonic_s=packet.linear_wall,raw_ready_wall_monotonic_s=packet.raw_wall,
               enhanced_ready_wall_monotonic_s=packet.enhanced_wall,decision_wall_monotonic_s=packet.classified_wall,
               first_delivered_native_s=t,first_delivered_wall_s=received,poll_native_s=None,poll_wall_s=None,
               ack_native_s=None,ack_wall_s=None,ack_actor_sha256=None,first_stop_action=False,sealed=True,
               payload_bytes=len(packet.enhanced),**dict(packet.classification))
            self.packets[i]=packet;self.live_rows.append(row)
            self.noisy.append(np.frombuffer(packet.raw,dtype="u1").reshape(216,384,3))
            self.enhanced.append(np.frombuffer(packet.enhanced,dtype="u1").reshape(216,384,3))
            self.origins.append(pose[0]);self.orientations.append(pose[1])

    def poll(self,t):
        enter=time.monotonic()
        super().poll(t)
        tick=round(t*50)
        ids=self.poll_groups[tick]
        packets=tuple(self.packets[i] for i in ids)
        for packet in packets:
            assert dict(packet.classification)["decision"]==self.live_rows[packet.frame_id]["decision"]
        self.poll_packets[tick]=packets
        leave=time.monotonic()
        for i in ids:self.live_rows[i].update(poll_enter_wall_s=enter,poll_exit_wall_s=leave)
        self.poll_trace.append(dict(native_s=t,enter_wall_s=enter,exit_wall_s=leave,consumed_ids=list(ids)))

    def ack(self,t,stamp,actor,frame,body):
        super().ack(t,stamp,actor,frame,body)
        for packet in self.poll_packets.get(round(t*50),()):
            i=packet.frame_id
            assert isinstance(packet.enhanced,bytes) and i not in self.motor_copy
            begin=time.monotonic();data=memoryview(packet.enhanced).tobytes()
            assert data is not packet.enhanced and len(data)==216*384*3 and data==packet.enhanced
            end=time.monotonic()
            self.motor_copy[i]=data
            self.live_rows[i].update(motor_copy_begin_wall_s=begin,motor_copy_end_wall_s=end)

    def finish(self):
        for f in self.complete_jobs:f.result()
        super().finish()
        for r in self.live_rows:
            i=r["frame_id"];r.update(self.publish_records[i])
            if self.audit_first:assert r["audit_end_wall_s"]<=r["publish_before_wall_s"]
            else:assert r["publish_after_wall_s"]<=r["audit_start_wall_s"]
            r.setdefault("motor_copy_begin_wall_s",None);r.setdefault("motor_copy_end_wall_s",None)
            r.setdefault("poll_enter_wall_s",None);r.setdefault("poll_exit_wall_s",None)
            r["consumer_rgb_sha256"]=sha(np.frombuffer(self.motor_copy[i],np.uint8)) if i in self.motor_copy else None
            if i in self.motor_copy:assert r["consumer_rgb_sha256"]==r["enhanced_sha"]
        ids=sorted(self.motor_copy)
        np.savez(self.output/"motor-rgb.npz",frame_id=np.array(ids,dtype="i4"),
                 enhanced_rgb=np.stack([np.frombuffer(self.motor_copy[i],np.uint8).reshape(216,384,3) for i in ids]))
        (self.output/"poll-events.json").write_text(json.dumps(dict(ticks=self.poll_trace),separators=(",",":"))+"\n")
        path=self.output/"camera.json";doc=json.loads(path.read_text());doc["frames"]=self.live_rows
        import hashlib
        src=Path(__import__("mixture").__file__)
        doc.update(assignment=self.assignment,restoration="live-frozen-sensor-only-S",rgb_detector_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                   publication="future-after-hashes" if self.audit_first else "future-before-hashes")
        path.write_text(json.dumps(doc,allow_nan=False,separators=(",",":"))+"\n")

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
            self.ready_frames.append(self.schedule(i,c,t))
            self.capture_close[i]=t
            self.captured+=1;self.partial=0;self.center_pose=None;self.waiting=[];self.early_sum=None

