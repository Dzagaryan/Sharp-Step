"""Chronological global-shutter acquisition of an exogenous world-material transition."""
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
PROJECT=RUNS.parent
V2=RUNS/"north-star-collider-scene-dev-v1"
WALL=RUNS/"north-star-wall-clock-v1"
sys.path[:0]=[str(V2),str(WALL),str(PROJECT/"control_gs")]
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import scene_v2
from render import Renderer,to_uint8
from tile_noise import TileNoise
from photon_restore import filter_rgb
from lamp_detector import detect
import gather_launcher

COLORS={"go":(23,215,23),"stop":(215,23,23)}
FRAME_COUNT=102
FRACTIONS=(np.arange(24,dtype="f8")+.5)/24-.5


def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def write(path,data):path.write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")


class LampWorld:
    def __init__(self,seed,decision,switch_s):
        if decision not in COLORS or not np.isfinite(switch_s):raise ValueError("Invalid lamp settings")
        self.scheduled=decision;self.switch_s=float(switch_s)
        self.view=Renderer.__new__(Renderer)
        scene_v2.fixed_scene(self.view,None,None,seed,True)
        self.view.call=gather_launcher.load()
        self.atlas={}
        for name,rgb in COLORS.items():
            atlas=self.view.atlas.copy()
            atlas[2,:,:]=rgb
            self.atlas[name]=atlas

    def acquire(self,times,pos,rot):
        accum=np.zeros_like(self.view.linear,dtype=np.float64);stop=[];area=[]
        for t,p,r in zip(times,pos,rot,strict=True):
            on=self.scheduled=="stop" and t>=self.switch_s
            self.view.atlas=self.atlas["stop" if on else "go"]
            self.view.paint(p,r)
            accum+=self.view.linear
            stop.append(bool(on));area.append(int(np.count_nonzero(self.view.ids==3)))
        return accum/len(times),stop,area


class StopCamera:
    def __init__(self,seed,decision,switch_s,output):
        self.seed=int(seed);self.output=Path(output);self.output.mkdir(exist_ok=True,parents=True)
        cv2.setNumThreads(1)
        self._world=LampWorld(self.seed,decision,switch_s)
        self.noise=TileNoise(self.seed,1000,"serial",pin=False)
        self.poses=deque(maxlen=32);self.frames=[];self._witness=[];self._raw=[];self._enhanced=[]
        self.first_stop=None;self._last=-float("inf");self._finished=False

    def telemetry(self,*args):pass

    def sample(self,t,cam_pos,cam_quat,gyro=None):
        t=float(t)
        if self._finished or t<=self._last:raise ValueError("Camera requires strictly increasing native samples")
        self._last=t
        self.poses.append((t,np.asarray(cam_pos,dtype="f8").copy(),np.asarray(cam_quat,dtype="f8").copy()))
        ready=[]
        while len(self.frames)<FRAME_COUNT:
            i=len(self.frames);c=(i+.5)/30.;close=c+.004
            if t<close-1.e-10:break
            op=c-.004;times=c+FRACTIONS*.008
            stamps,p,q=map(np.asarray,zip(*self.poses))
            if len(stamps)<2 or stamps[0]>times[0] or stamps[-1]<times[-1]:
                raise ValueError(f"Camera pose history does not span exposure {i}")
            optical_position=np.stack([np.interp(times,stamps,axis) for axis in p.T],axis=1)
            orientation=Slerp(stamps,Rotation.from_quat(q[:,[1,2,3,0]]))(times).as_matrix()
            self.noise.prepare(i,8)
            linear,flags,area=self._world.acquire(times,optical_position,orientation)
            raw=self.noise.acquire(linear,i,8);raw_ready=time.monotonic()
            enhanced=filter_rgb(raw,1000,8);enhanced_ready=time.monotonic()
            decision=detect(enhanced);decision_ready=time.monotonic()
            row=dict(frame_id=i,center_s=c,open_s=op,close_s=close,complete_native_s=t,raw_sha=digest(raw),enhanced_sha=digest(enhanced),
                     wall_raw_ready_s=raw_ready,wall_enhanced_ready_s=enhanced_ready,raw_ready_wall_monotonic_s=raw_ready,
                     enhanced_ready_wall_monotonic_s=enhanced_ready,decision_wall_monotonic_s=decision_ready,**decision)
            if self.first_stop is None and decision["decision"]=="stop":
                keys=("frame_id","center_s","complete_native_s","raw_ready_wall_monotonic_s","enhanced_ready_wall_monotonic_s","decision_wall_monotonic_s")
                self.first_stop={k:row[k] for k in keys}
            self._raw.append(raw);self._enhanced.append(enhanced);self.frames.append(row);ready.append(row.copy())
            area_stop=sum(count for count,flag in zip(area,flags) if flag)
            self._witness.append(dict(frame_id=i,subframe_s=times.tolist(),stop_subframes=flags,stop_sample_count=sum(flags),panel_pixels=area,
                visible_stop_subframes=sum(flag and n>=64 for flag,n in zip(flags,area)),stop_pixel_time_fraction=area_stop/sum(area) if sum(area) else 0.,
                clean_sha256=digest(to_uint8(linear))))
        return ready

    def finish(self):
        if self._finished:return
        self.noise.close()
        if len(self.frames)!=FRAME_COUNT:raise ValueError(f"Expected 102 completed exposures, got {len(self.frames)}")
        source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (HERE/"optical.py",HERE/"lamp_detector.py",V2/"scene_v2.py",WALL/"scene_avx2_gather.cpp",WALL/"tile_noise.py",PROJECT/"control_gs/photon_restore.py")}
        np.savez(self.output/"camera.npz",raw_rgb=np.stack(self._raw),enhanced_rgb=np.stack(self._enhanced))
        write(self.output/"camera.json",dict(schema="sharpstep-visual-stop-camera-v1",seed=self.seed,exposure_ms=8,frame_count=len(self.frames),first_stop=self.first_stop,frames=self.frames,source_sha256=source))
        write(self.output/"lamp-optics.json",dict(scheduled_state=self._world.scheduled,switch_s=self._world.switch_s,material_rgb=COLORS,frames=self._witness,
                                                  world_object_id=3,world_aabb_m=self._world.view.scene["objects"][0],subframes=24))
        self._raw.clear();self._enhanced.clear();self._finished=True
