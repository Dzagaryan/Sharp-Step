"""Frozen shutter estimator uses only an actual earlier RGB at this camera's motor-facing receipt."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import importlib.util,hashlib,json,os,sys,time,traceback
import numpy as np
ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod);return mod
def read(p):return json.loads(p.read_text())
fast=load("shared_fast_live",RUNS/"north-star-acquisition-live-dev-v1/system.py")
phase=fast.early.phase_camera
from shot_readout import PreparedTileNoise
from radiance import accelerated_groups
model_dir=RUNS/"north-star-observed-light-pre-v1"
policy=load("sensorless_observed_light",model_dir/"light_policy.py");trained=read(model_dir/"model.json")
D=read(ROOT/"design.json")
def main():
    mode,name,branch,arm,kind=sys.argv[1:];assert [name,branch,arm,kind] in D["order"] and mode=="live"
    cond=D["conditions"][arm];wanted=cond["exposure"];camera_light=cond["electrons"]
    cameras=[];noises=[];linear=[];post=[]
    class Noise(PreparedTileNoise):
        def __init__(self,seed,default,mode,*args,**kwargs):
            assert default==1000
            super().__init__(seed,camera_light,mode,*args,**kwargs);noises.append(self)
        def acquire(self,arr,i,ms):
            assert not arr.flags.writeable and arr.dtype==np.float64
            linear.append((i,ms,arr));return super().acquire(arr,i,ms)
    class Camera(phase.PhaseCamera):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.fixed=wanted
            self.decision_head=None
            assert wanted in (8,20)
            self.observed={};self.chosen={};cameras.append(self)
            self.photon.kind="photon_raw";self.photon.startup_exposure=20 if wanted is None else wanted
            assert self.photon.restoration.endswith("_pre")
            lock=float(np.floor((phase.center(0,self.camera_phase_s)-.020)*200+1e-8)/200)
            start=time.monotonic()
            self.photon.prepare_exposures(lock)
            end=time.monotonic()
            assert list(self.photon.plan)==[0]
            p=self.photon.plan[0];self.programmed[0]=dict(native_lock_s=lock,native_called_s=lock,host_prepare_s=start,
                host_maps_ready_s=end,ms=self.photon.exposure_ms(0),selection=p["selection"],candidate=self.choices[0],before_physics=True)
        def ack(self,t,stamp,actor,frame,body):
            super().ack(t,stamp,actor,frame,body)
            # A fixed shutter needs only the original actuation acknowledgment and copy.
        def choose(self,lock):
            i=len(self.photon.plan);center=phase.center(i,self.camera_phase_s);now=time.monotonic()
            row=dict(frame=i,ms=self.fixed,policy_ms=self.fixed,cutoff_s=lock,center_s=center,requested_history=None,
                source=None,input_reason="fixed_without_observer",trace=None,
                policy_started_host_s=now,policy_completed_host_s=time.monotonic())
            self.choices[i]=row;self.chosen[i]=row
            return self.fixed,"fixed"
    original=fast.photon_servo.PhotonServo.restored_image
    def restore(head,job,gyro):
        image=original(head,job,gyro)
        assert image is job["raw"]
        post.append([job["index"],head.exposure_ms(job["index"]),time.monotonic()]);return image
    nat=fast.early.native
    with ExitStack() as stack:
        for mod,attr,val in ((phase,"PHASE",D["camera_phase_s"]),(nat,"PHASE",D["camera_phase_s"]),(nat,"ROOT",ROOT),
           (nat,"active_phase",fast.early.active_phase),(nat,"PhaseCamera",Camera),(fast.tile_photon_launcher,"TileNoise",Noise),
           (fast.photon_servo.PhotonServo,"restored_image",restore)):
            stack.enter_context(patch.object(mod,attr,val))
        witness=stack.enter_context(accelerated_groups(phase.base.WindowCamera));nat.main()
    cam,=cameras;nn,=noises
    assert len(linear)==len(post)==len(cam.chosen)==102
    folder=ROOT/"cases"/"-".join((name,branch,arm,kind))
    for file in ("vision/camera.json","controller.json"):
        x=read(folder/file);x.update(restoration="RAW",post_modalities="RAW",shutter_policy=cond["policy"],cadence_hz=30)
        phase.base.write(folder/file,x)
    tile=folder/"vision/photon-tiles.json"
    if tile.is_file():
        v=read(tile);v["mode_independent_rng"]="SeedSequence [289612, scene_seed, frame_index, actual_electrons_at_8_ms, exposure_ms, tile_index, kind] PCG64"
        phase.base.write(tile,v)
    phase.base.write(folder/"acquisition-evidence.json",dict(
        sensor_electrons_at_8ms=nn.light,restoration="RAW",policy=cond["policy"],chosen=cam.chosen,observed=cam.observed,radiance=witness,
        shot_timing=nn.records,post=post,linear_sha256=[hashlib.sha256(a).hexdigest() for i,ms,a in linear],
        model_sha=hashlib.sha256((model_dir/"model.json").read_bytes()).hexdigest(),code_sha=hashlib.sha256((model_dir/"light_policy.py").read_bytes()).hexdigest()))
if __name__=="__main__":
    try:main()
    except BaseException:
        traceback.print_exc();sys.stderr.flush();sys.stdout.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
