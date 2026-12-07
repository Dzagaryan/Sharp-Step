"""Integrate the registered GS48 camera on independent worker buffers for wall-clock profiling."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from render import Renderer
from visual_servo import ServoVision


def pinned_pool(workers,variable):
    import itertools
    import os
    configured=os.environ.get(variable,'')
    if not configured:return ThreadPoolExecutor(max_workers=workers)
    cpus=tuple(int(x) for x in configured.split(','))
    sequence=itertools.cycle(cpus)
    def bind():os.sched_setaffinity(0,{next(sequence)})
    return ThreadPoolExecutor(max_workers=workers,initializer=bind)


def vector_camera_kernel():
    """Build the four-ray AVX2 implementation under a source-keyed temporary path."""
    import ctypes
    import hashlib
    import os
    from pathlib import Path
    import subprocess
    import tempfile
    import render
    source=Path(__file__).resolve().parents[1]/'runs/north-star-wall-clock-v1/scene_avx2.cpp'
    key=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    flags=['-O3','-mavx2','-ffp-contract=off','-std=c++17','-shared','-fPIC']
    root=Path(tempfile.gettempdir())/f'sharpstep-gs-{os.getuid()}'
    root.mkdir(exist_ok=True)
    library=root/f'wall-avx2-{key}.so'
    if not library.is_file():
        temp=library.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run(['g++',*flags,str(source),'-o',str(temp)],check=True)
        temp.replace(library)
    result=ctypes.CDLL(str(library)).scene_image
    result.argtypes=render.load_kernel().argtypes
    result.restype=None
    return result


class ConcurrentIntegrator:
    def __init__(self, view, workers):
        self.pool=pinned_pool(workers,'SHARPSTEP_RENDER_CPUS')
        self.views=[]
        for _ in range(workers):
            slot=copy(view)
            slot.linear=np.empty_like(view.linear)
            slot.depth=np.empty_like(view.depth)
            slot.ids=np.empty_like(view.ids)
            self.views.append(slot)

    @staticmethod
    def block(slot, positions, rotations):
        accum=np.zeros_like(slot.linear,dtype=np.float64)
        for p,r in zip(positions,rotations):
            slot.paint(p,r)
            accum+=slot.linear
        return accum

    def radiance(self, positions, rotations):
        groups=np.array_split(np.arange(len(positions)),min(len(self.views),len(positions)))
        results=[self.pool.submit(self.block,slot,positions[group],rotations[group]) for slot,group in zip(self.views,groups)]
        summed=results[0].result()
        for f in results[1:]:
            summed+=f.result()
        return summed/len(positions)


class ConcurrentServo(ServoVision):
    def __init__(self,*args,workers,**kwargs):
        super().__init__(*args,**kwargs)
        if self.mode!="raw" or not self.trace_only:
            raise ValueError("This paced control uses raw RGB and telemetry-only output")
        self.workers=workers
        self.integrator=None

    def sample(self,t,position,quat,gyro):
        self.poses.append((t,position,quat))
        if t+1e-9>=self.next_imu:
            self.imu.append((t+self.imu_delay,t,np.asarray(gyro).copy()))
            self.next_imu+=self.imu_period
        self.evaluate_ready(t)
        if self.next_frame>=self.frame_count:
            return
        center=(self.next_frame+.5)/30
        if t+1e-9<center+.010:
            return
        clocks=np.array([p[0] for p in self.poses])
        positions=np.array([p[1] for p in self.poses])
        orientations=np.array([p[2] for p in self.poses])[:,[1,2,3,0]]
        assert clocks[0]<=center-.010 and clocks[-1]>=center+.010-1e-9
        times=center+np.r_[0.,((np.arange(self.subframes)+.5)/self.subframes-.5)*.020]
        origins=np.column_stack([np.interp(times,clocks,col) for col in positions.T])
        rotations=Slerp(clocks,Rotation.from_quat(orientations))(times).as_matrix()
        if self.camera is None:
            self.camera=Renderer.from_pose(origins[0],rotations[0],self.seed,True)
            self.integrator=ConcurrentIntegrator(self.camera,self.workers)
        self.camera.paint(origins[0],rotations[0])
        box_x=np.where(self.camera.ids==3)[1]
        self.target_centers.append(float(box_x.mean()) if box_x.size else np.nan)
        self.origins.append(origins[0])
        self.orientations.append(rotations[0])
        image=self.camera_output(self.integrator.radiance(origins[1:],rotations[1:]),self.next_frame)
        self.process(self.next_frame,center,image)
        self.next_frame+=1
        self.evaluate_ready(t)

    def finish(self):
        super().finish()
        self.integrator.pool.shutdown()


class StreamingServo(ServoVision):
    """Render newly bracketed subframe poses while the simulator processes the next ticks."""
    def __init__(self,*args,workers,**kwargs):
        from functools import lru_cache
        from threading import local
        import render
        super().__init__(*args,**kwargs)
        if self.mode!="raw" or not self.trace_only:
            raise ValueError("The wall-clock camera benchmark expects raw RGB")
        self.pool=pinned_pool(workers,'SHARPSTEP_RENDER_CPUS')
        self.thread_buffer=local()
        self.partial=0
        self.waiting=[]
        self.sum=None
        render.texture_atlas=lru_cache(maxsize=1)(render.texture_atlas)
        render.texture_atlas(self.seed)
        render.load_kernel()

    def paint_one(self,position,rotation):
        if not hasattr(self.thread_buffer,"view"):
            slot=copy(self.camera)
            slot.linear=np.empty_like(self.camera.linear)
            slot.depth=np.empty_like(self.camera.depth)
            slot.ids=np.empty_like(self.camera.ids)
            self.thread_buffer.view=slot
        slot=self.thread_buffer.view
        # Transfer the output buffer to the exposure reducer. A subsequent task
        # gets a distinct buffer and does not copy 1 MB after each ray cast.
        slot.linear=np.empty_like(slot.linear)
        slot.paint(position,rotation)
        return slot.linear

    def sample(self,t,position,quat,gyro):
        self.poses.append((t,position,quat))
        if t+1e-9>=self.next_imu:
            self.imu.append((t+self.imu_delay,t,np.array(gyro).copy()))
            self.next_imu+=self.imu_period
        self.evaluate_ready(t)
        if self.next_frame>=self.frame_count:
            return
        center=(self.next_frame+.5)/30
        times=center+((np.arange(self.subframes)+.5)/self.subframes-.5)*.020
        available=np.searchsorted(times,t+1e-10,side="right")
        if not available or (self.camera is None and t<center):
            return
        clocks=np.array([p[0] for p in self.poses])
        positions=np.stack([p[1] for p in self.poses])
        angles=np.stack([p[2] for p in self.poses])[:,[1,2,3,0]]
        rotations=Slerp(clocks,Rotation.from_quat(angles))
        def pose_at(tquery):
            o=np.column_stack([np.interp(tquery,clocks,x) for x in positions.T])
            return o,rotations(np.asarray(tquery).clip(clocks[0],clocks[-1])).as_matrix()
        if self.camera is None:
            origin,rot=pose_at([center])
            self.camera=Renderer.from_pose(origin[0],rot[0],self.seed,True)
        if self.sum is None:
            self.sum=np.zeros_like(self.camera.linear,dtype=np.float64)
        if available>self.partial:
            nxt=times[self.partial:available]
            assert nxt[0]>=clocks[0]-1e-9
            origins,mats=pose_at(nxt)
            self.waiting.extend(self.pool.submit(self.paint_one,p,r) for p,r in zip(origins,mats))
            self.partial=available
        closing=t+1e-9>=center+.010
        # Preserve integration order. Join unfinished work only after the shutter closes.
        while self.waiting and (closing or self.waiting[0].done()):
            self.sum+=self.waiting.pop(0).result()
        if not closing:
            return
        assert self.partial==self.subframes
        origin,rot=pose_at([center])
        self.camera.paint(origin[0],rot[0])
        xs=np.where(self.camera.ids==3)[1]
        self.target_centers.append(float(xs.mean()) if xs.size else np.nan)
        self.origins.append(origin[0])
        self.orientations.append(rot[0])
        image=self.camera_output(self.sum/self.subframes,self.next_frame)
        self.sum=None
        self.partial=0
        self.process(self.next_frame,center,image)
        self.next_frame+=1
        self.evaluate_ready(t)

    def finish(self):
        super().finish()
        self.pool.shutdown()


class AsynchronousServo(StreamingServo):
    """Render every real subframe once its physical pose is bracketed, never block the simulation at closure."""
    def __init__(self,*args,workers,controller_grace_ms=0.,camera_phase_ms=0.,**kwargs):
        from collections import deque
        super().__init__(*args,workers=workers,**kwargs)
        self.finisher=pinned_pool(1,'SHARPSTEP_FINISH_CPU')
        self.ready_frames=deque()
        self.captured=0
        self.center_pose=None
        self.deliveries=[]
        self.offsets=((np.arange(self.subframes)+.5)/self.subframes-.5)*.020
        self.early_sum=None
        self.controller_grace_s=controller_grace_ms*.001
        self.grace_calls=[]
        self.camera_phase_s=camera_phase_ms*.001
        if abs(self.camera_phase_s)>.005:
            raise ValueError('Development phase sweep is limited to ±5 ms; all exposure times must remain physically covered')

    @staticmethod
    def add_group(summed,samples):
        for sample in samples:summed+=sample.result()

    def complete(self,index,center,summed,center_pose):
        import hashlib
        import time
        from render import to_uint8
        # Each exposure is summed in chronological order using float64, as in the registered renderer.
        start=time.monotonic()
        rgb=to_uint8(summed/self.subframes)
        delivery=time.monotonic()
        target=self.find_box(rgb)
        detected=time.monotonic()
        pos,rot=center_pose
        return (index,center,pos,rot,target,start,delivery,detected,hashlib.sha256(rgb).hexdigest())

    def drain(self,t):
        import time
        while self.ready_frames and self.ready_frames[0].done():
            index,c,pos,rot,target,start,delivery,detected,rgb_sha=self.ready_frames.popleft().result()
            # The t timestamp is the first actual simulator poll after RGB and target detection finished.
            # The main thread can issue the result immediately on this tick only after drain has returned.
            self.next_frame+=1
            self.origins.append(pos);self.orientations.append(rot)
            row=dict(frame_id=index,center_s=c,ready_s=c+.010,exposure_ms=20.,cutoff_s=c+.010,
                     service_start_s=None,measured_service_ms=(detected-delivery)*1000,output_s=t,
                     imu_measured_s=None,last_command_s=None,target_u_px=target,used_s=None,
                     yaw_command_rad_s=None,status='pending')
            self.pending.append(dict(index=index,evaluated=True,output=t,row=row))
            self.rows.append(row)
            self.deliveries.append(dict(frame_id=index,rgb_sha256=rgb_sha,wall_completed=delivery,wall_detection_done=detected,
                                        wall_first_poll=time.monotonic(),wall_finisher_start=start))

    def steer(self,t,base_yaw):
        import time
        from concurrent.futures import TimeoutError
        self.drain(t)
        if self.controller_grace_s and self.ready_frames and not self.pending:
            # Only already-closed exposures can enter this queue. Waiting a bounded
            # number of host milliseconds can avoid missing an entire 20 ms motor tick.
            start=time.monotonic()
            try:self.ready_frames[0].result(timeout=self.controller_grace_s)
            except TimeoutError:pass
            self.grace_calls.append((t,(time.monotonic()-start)*1000))
            self.drain(t)
        return super().steer(t,base_yaw)

    def sample(self,t,position,quat,gyro):
        self.last_sample_time=t
        self.poses.append((t,position,quat));self.drain(t)
        if self.captured>=self.frame_count:return
        c=(self.captured+.5)/30+self.camera_phase_s;times=c+self.offsets
        available=np.searchsorted(times,t+1e-10,side='right')
        if not available or self.camera is None and t<c:return
        clocks=np.array([p[0] for p in self.poses]);positions=np.stack([p[1] for p in self.poses]);quats=np.stack([p[2] for p in self.poses])[:,[1,2,3,0]]
        include_center=self.center_pose is None and t>=c-1e-10
        query=times[self.partial:available]
        if include_center:query=np.r_[query,c]
        if len(query):
            assert query.min()>=clocks[0]-1e-9 and query.max()<=clocks[-1]+1e-9
            origins=np.stack([np.interp(query,clocks,xyz) for xyz in positions.T],axis=-1)
            rotations=Slerp(clocks,Rotation.from_quat(quats))(query.clip(clocks[0],clocks[-1])).as_matrix()
            if include_center:
                self.center_pose=origins[-1],rotations[-1]
                origins,rotations=origins[:-1],rotations[:-1]
            if self.camera is None:self.camera=Renderer.from_pose(*self.center_pose,self.seed,True)
            if self.early_sum is None:self.early_sum=np.zeros_like(self.camera.linear,dtype=np.float64)
            futures=[self.pool.submit(self.paint_one,pos,mat) for pos,mat in zip(origins,rotations)]
            if futures:self.waiting.append(self.finisher.submit(self.add_group,self.early_sum,futures))
        self.partial=available
        if t>=c+.010-1e-9:
            assert self.partial==self.subframes and self.center_pose is not None
            # Finisher is FIFO. An eventual failure in a group must propagate to the caller.
            def completed(groups,frame,center,summed,center_pose):
                for future in groups:future.result()
                return self.complete(frame,center,summed,center_pose)
            self.ready_frames.append(self.finisher.submit(completed,self.waiting,self.captured,c,self.early_sum,self.center_pose))
            self.captured+=1;self.partial=0;self.center_pose=None;self.waiting=[];self.early_sum=None

    def finish(self):
        # A genuine missed deadline must remain visible; outcomes never get retrospectively applied.
        self.finisher.shutdown();self.pool.shutdown()
        if self.ready_frames:self.drain(self.last_sample_time)
        # Ground-truth box labels serve scoring only. RGB steering consumed above
        # is fully rendered with all subframes before motor application.
        for pos,rot in zip(self.origins,self.orientations):
            self.camera.paint(pos,rot)
            xs=np.where(self.camera.ids==3)[1]
            self.target_centers.append(float(xs.mean()) if xs.size else np.nan)
        from render import write_json
        write_json(self.output/'async-delivery.json',self.deliveries)
        write_json(self.output/'control-grace.json',{'maximum_requested_ms':self.controller_grace_s*1000,'polls':self.grace_calls})
        ServoVision.finish(self)
