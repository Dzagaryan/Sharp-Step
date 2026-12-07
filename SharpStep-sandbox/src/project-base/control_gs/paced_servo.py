"""Measure actual host time of a paced PhysX camera-to-actuator loop, including simulator work."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from motions_isaac import STAND, collect
from render import write_json


class PacedServo:
    def __init__(self, vision, paced=True):
        self.vision = vision
        self.paced = paced
        self.epoch = None
        self.ticks = []
        self.uses = {}
        self.frame_renders = []
        self.sample_spans = []
        self.tick_gaps = []
        self.requested_sleep = []
        self.last_exit = None

    def __getattr__(self, name):
        return getattr(self.vision,name)

    def sample(self, t, *data):
        now = time.monotonic()
        if self.epoch is None:
            self.epoch = now-t
        if self.last_exit is not None:
            self.tick_gaps.append(now-self.last_exit)
        pause = self.epoch+t-now
        if self.paced and pause > 0:
            time.sleep(pause)
        self.requested_sleep.append(max(0,pause) if self.paced else 0.)
        start = time.monotonic()-self.epoch
        self.ticks.append([t,start])
        last = self.vision.next_frame
        self.vision.sample(t,*data)
        self.last_exit=time.monotonic()
        self.sample_spans.append(self.last_exit-self.epoch-start)
        if self.vision.next_frame>last:
            self.frame_renders.append([last,start,time.monotonic()-self.epoch])

    def applied(self,t,yaw,action):
        before=len(self.vision.applied_rows)
        self.vision.applied(t,yaw,action)
        if len(self.vision.applied_rows)>before:
            self.uses[self.vision.applied_rows[-1]["frame_id"]]=time.monotonic()-self.epoch

    def finish(self):
        self.vision.finish()
        ticks,observed = np.asarray(self.ticks).T
        rows=[]
        for frame in self.vision.rows:
            i=frame["frame_id"]
            center=frame["center_s"]
            actual=float(np.interp(center,ticks,observed))
            used=self.uses.get(i)
            rows.append({"frame_id":i,"sim_center_s":center,"observed_center_s":actual,
                         "host_used_s":used,"scheduled_center_to_use_ms":(used-center)*1000 if used is not None else None,
                         "observed_center_to_use_ms":(used-actual)*1000 if used is not None else None})
        ages=[r["scheduled_center_to_use_ms"] if r["host_used_s"] is not None else np.inf for r in rows]
        q=np.quantile(ages,.95,method="inverted_cdf") if ages else np.inf
        span=observed[-1]-observed[0]
        physical=[r['observed_center_to_use_ms'] if r['host_used_s'] is not None else np.inf for r in rows]
        physical_p95=np.quantile(physical,.95,method='inverted_cdf') if physical else np.inf
        captured=len(rows)
        def span_stats(seq):
            return {"total_ms":float(np.sum(seq)*1000),"p50_ms":float(np.median(seq)*1000),"p95_ms":float(np.percentile(seq,95)*1000)}
        write_json(self.vision.output/"wall-clock.json",{"clock":"monotonic seconds since first native tick; paced to real time, lag retained",
                  "epoch_monotonic_s":self.epoch,
                  "sim_elapsed_s":float(ticks[-1]-ticks[0]),"host_elapsed_s":float(span),"real_time_factor":float((ticks[-1]-ticks[0])/span),
                  "n":captured,"intended_frames":self.vision.frame_count,"applied_frames":len(self.uses),"paced":self.paced,
                  "p95_scheduled_to_apply_ms":float(q) if np.isfinite(q) else None,
                  "p95_observed_to_apply_ms":float(physical_p95) if np.isfinite(physical_p95) else None,
                  "within_budget_fraction":float(np.mean(np.array(ages)<=1000/30)) if captured else None,
                  "observed_within_budget_fraction":float(np.mean(np.array(physical)<=1000/30)) if captured else None,
                  "p95_camera_emulation_and_service_ms":float(np.quantile([(end-begin)*1000 for _,begin,end in self.frame_renders],.95)) if self.frame_renders else None,
                  "host_components":{"native_physics_actor_and_recorder_between_samples":span_stats(self.tick_gaps),
                                     "vision_callback":span_stats(self.sample_spans),"pacing_target_sleep":span_stats(self.requested_sleep)},
                  "ticks":self.ticks,"capture_work":self.frame_renders,"frames":rows})


class NoCamera:
    """Measure CPU physics, actor, telemetry and recorder without any supplied video."""
    def __init__(self,output):
        self.output=output
        self.frame_count=0
        self.next_frame=0
        self.rows=[]
        self.applied_rows=[]
    def sample(self,t,*data):pass
    def steer(self,t,base_yaw):return base_yaw
    def applied(self,t,yaw,action):pass
    def finish(self):pass


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--design",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--clip",default="01")
    p.add_argument("--assets",type=Path,default=STAND/"assets/go2-rough")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--subframes",type=int,choices=[24,48])
    p.add_argument("--stream",action="store_true")
    p.add_argument("--no-camera",action="store_true",help="diagnostic physics/actor run without image feedback")
    p.add_argument("--unpaced",action="store_true",help="diagnostic maximum throughput without enforcing real-time tick deadlines")
    p.add_argument("--actor-threads",type=int,default=1)
    p.add_argument("--avx2",action="store_true",help="use the numerically checked four-ray renderer")
    p.add_argument("--async-camera",action="store_true",help="continue physics while late subframes finish, with real RGB readiness")
    p.add_argument("--controller-grace-ms",type=float,default=0.,help="maximum host wait at control tick for an already closed exposure")
    p.add_argument("--camera-phase-ms",type=float,default=0.,help="advance or delay all camera triggers at fixed shutter length and 30 FPS")
    args=p.parse_args()
    try:
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,device="cpu")
        import torch
        torch.set_num_threads(args.actor_threads)
        from visual_servo import ServoVision
        if args.avx2:
            import render
            from concurrent_camera import vector_camera_kernel
            kernel=vector_camera_kernel()
            render.load_kernel=lambda:kernel
        d=json.loads(args.design.read_text())
        r=next(x for x in d["clips"] if x["clip_id"]==args.clip)
        params=(args.output/"vision",r["scene_seed"],"raw",d["frames"])
        n=args.subframes or d["subframes"]
        if args.no_camera:
            v=NoCamera(args.output/"vision")
        elif args.async_camera:
            from concurrent_camera import AsynchronousServo
            v=AsynchronousServo(*params,workers=args.workers,controller_grace_ms=args.controller_grace_ms,camera_phase_ms=args.camera_phase_ms,subframes=n,trace_only=True)
        elif args.stream:
            from concurrent_camera import StreamingServo
            v=StreamingServo(*params,workers=args.workers,subframes=n,trace_only=True)
        elif args.workers>1:
            from concurrent_camera import ConcurrentServo
            v=ConcurrentServo(*params,workers=args.workers,subframes=n,trace_only=True)
        else:
            v=ServoVision(*params,subframes=n,trace_only=True)
        if args.workers<1:
            raise ValueError("A positive worker count is required")
        args.output=args.output/"physics"
        recorder=PacedServo(v,paced=not args.unpaced)
        collect(args,recorder)
        recorder.finish()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
