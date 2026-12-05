"""PhysX wall-clock loop for the unmodified active PhotonServo exposure and enhancement methods."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from scipy.spatial.transform import Rotation,Slerp
HERE=Path(__file__).resolve().parent;STAND=HERE.parents[1];sys.path.insert(0,str(STAND/'control_gs'))
from concurrent_camera import AsynchronousServo
from gather_launcher import load
from paced_servo import PacedServo
from render import Renderer,save_npz,to_uint8,write_json
from motions_isaac import collect


def digest(array):return hashlib.sha256(array).hexdigest()


class LivePhoton(AsynchronousServo):
    def __init__(self,output,seed,frames,workers,subframes,grace_ms,capture,restoration,light):
        from photon_servo import PhotonServo
        super().__init__(output,seed,'raw',frames,workers=workers,subframes=subframes,trace_only=True,controller_grace_ms=grace_ms)
        mode='raw' if restoration=='photon' else 'sensor'
        self.photon=PhotonServo(output,seed,mode,frames,capture=capture,restoration=restoration,light=light,subframes=subframes,trace_only=True)
        self.programmed={};self.stages=[];self.noisy=[];self.enhanced=[]

    def telemetry(self,*args):self.photon.telemetry(*args)
    def stance(self,*args):self.photon.stance(*args)
    def issued(self,*args):self.photon.issued(*args)

    def sample(self,t,position,quat,gyro):
        self.last_sample_time=t;self.poses.append((t,position,quat));self.drain(t)
        n=len(self.photon.plan);before=time.monotonic();self.photon.prepare_exposures(t);after=time.monotonic()
        for i in range(n,len(self.photon.plan)):
            plan=self.photon.plan[i]
            # The end of complete precomputation is an intentionally conservative bound on programming time.
            self.programmed[i]=dict(lock_s=plan['lock_s'],called_on_tick=t,wall_prepare_start=before,wall_maps_ready=after,
                                     wall_camera_choice_ready=before+plan['capture_cost_ms']*.001,exposure_ms=plan['exposure_ms'],reason=plan['selection'])
        if self.captured>=self.frame_count:return
        i=self.captured
        if i not in self.photon.plan:return
        c=self.photon.plan[i]['center_s'];exposure=self.photon.exposure_ms(i)/1000
        times=c+((np.arange(self.subframes)+.5)/self.subframes-.5)*exposure
        available=np.searchsorted(times,t+1e-10,side='right')
        if not available or self.camera is None and t<c:return
        clocks=np.array([p[0] for p in self.poses]);pos=np.stack([p[1] for p in self.poses]);q=np.stack([p[2] for p in self.poses])[:,[1,2,3,0]]
        include_center=self.center_pose is None and t>=c-1e-10
        query=times[self.partial:available]
        if include_center:query=np.r_[query,c]
        if len(query):
            assert query.min()>=clocks[0]-1e-9 and query.max()<=clocks[-1]+1e-9
            positions=np.stack([np.interp(query,clocks,col) for col in pos.T],axis=-1)
            rr=Slerp(clocks,Rotation.from_quat(q))(query.clip(clocks[0],clocks[-1])).as_matrix()
            if include_center:self.center_pose=(positions[-1],rr[-1]);positions,rr=positions[:-1],rr[:-1]
            if self.camera is None:self.camera=Renderer.from_pose(*self.center_pose,self.seed,True)
            if self.early_sum is None:self.early_sum=np.zeros_like(self.camera.linear,dtype=np.float64)
            futures=[self.pool.submit(self.paint_one,p,m) for p,m in zip(positions,rr)]
            if futures:self.waiting.append(self.finisher.submit(self.add_group,self.early_sum,futures))
        self.partial=available
        if t>=c+exposure/2-1e-9:
            assert self.partial==self.subframes and self.center_pose is not None
            self.ready_frames.append(self.finisher.submit(self.complete_photon,self.waiting,i,c,self.early_sum,self.center_pose))
            self.captured+=1;self.partial=0;self.center_pose=None;self.waiting=[];self.early_sum=None

    def complete_photon(self,groups,i,center,frame_sum,pose):
        for future in groups:future.result()
        start=time.monotonic();linear=frame_sum/self.subframes
        before_noise=time.monotonic();raw=self.photon.camera_output(linear,i);raw_ready=time.monotonic()
        out=self.photon.restored_image({'index':i,'center':center,'raw':raw,'cutoff':center+self.photon.exposure_ms(i)/2000.},None)
        restored=time.monotonic();target=self.find_box(out);detected=time.monotonic();rgb_sha=digest(out)
        self.noisy.append(raw);self.enhanced.append(out)
        self.stages.append(dict(frame_id=i,exposure_ms=self.photon.exposure_ms(i),wall_linear_ready=before_noise,wall_noisy_ready=raw_ready,
                                wall_enhanced_ready=restored,wall_target_ready=detected,integrated_rgb_sha256=digest(to_uint8(linear)),
                                noisy_rgb_sha256=digest(raw),enhanced_rgb_sha256=rgb_sha))
        pos,rot=pose
        return i,center,pos,rot,target,start,restored,detected,rgb_sha

    def drain(self,t):
        before=len(self.rows);super().drain(t)
        for row in self.rows[before:]:
            i=row['frame_id'];ms=self.photon.exposure_ms(i);row['exposure_ms']=ms;row['ready_s']=row['center_s']+ms/2000.;row['cutoff_s']=self.photon.plan[i]['lock_s']

    def finish(self):
        super().finish()
        # Durable image arrays are written after the timed physical pass. In-loop enhancement,
        # downstream detection and the actual actuator callback were all completed in real time.
        assert len(self.stages)==len(self.noisy)==len(self.enhanced)==self.frame_count
        save_npz(self.output/'photon-rgb.npz',{'noisy_rgb':np.stack(self.noisy),'enhanced_rgb':np.stack(self.enhanced)})
        active={i:{k:v for k,v in p.items() if k!='pose'} for i,p in self.photon.plan.items()}
        write_json(self.output/'photon-stages.json',dict(capture=self.photon.capture,restoration=self.photon.kind,light=self.photon.light,
                   source_sha256=self.photon.source_sha256,preparation=self.programmed,plans=active,frames=self.stages))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--design',type=Path,required=True);parser.add_argument('--clip',required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--capture',required=True);parser.add_argument('--restoration',required=True);parser.add_argument('--light',type=int,default=1000);parser.add_argument('--subframes',type=int,default=24);parser.add_argument('--workers',type=int,default=6);parser.add_argument('--grace-ms',type=float,default=3.)
    args=parser.parse_args();args.assets=STAND/'assets/go2-rough'
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    import torch,render
    torch.set_num_threads(1);kernel=load();render.load_kernel=lambda:kernel
    d=json.loads(args.design.read_text());s=next(i for i in d['clips'] if i['clip_id']==args.clip)
    v=LivePhoton(args.output/'vision',s['scene_seed'],d['frames'],args.workers,args.subframes,args.grace_ms,args.capture,args.restoration,args.light)
    recorder=PacedServo(v);args.output=args.output/'physics';collect(args,recorder);recorder.finish()

if __name__=='__main__':
    try:main()
    except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
