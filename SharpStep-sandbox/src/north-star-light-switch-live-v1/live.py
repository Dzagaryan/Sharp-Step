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
from live_weighted import graded_window
model_dir=RUNS/"north-star-observed-light-pre-v1"
policy=load("sensorless_observed_light",model_dir/"light_policy.py");trained=read(model_dir/"model.json")
D=read(ROOT/"design.json")
def main():
    mode,name,branch,arm,kind=sys.argv[1:];assert [name,branch,arm,kind] in D["order"] and mode=="live"
    cond=D["conditions"][arm];wanted=cond["exposure"]
    s=next(x for x in D["clips"] if x["clip_id"]==name)
    cameras=[];noises=[];linear=[];post=[]
    class Noise(PreparedTileNoise):
        def __init__(self,seed,default,mode,*args,**kwargs):
            assert default==1000
            super().__init__(seed,1000,mode,*args,**kwargs);noises.append(self)
        def rng(self,index,tile,ms,kind):
            return np.random.default_rng(np.random.SeedSequence([289612,self.seed,index,D["noise_stream"],ms,tile,kind]))
        def acquire(self,arr,i,ms):
            assert not arr.flags.writeable and arr.dtype==np.float64
            levels=optical[i]["levels"];assert len(levels)==24
            self.light=sum(levels)/24.
            linear.append((i,ms,arr));return super().acquire(arr,i,ms)
    class Camera(phase.PhaseCamera):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.fixed=wanted
            self.decision_head=policy.Policy(trained) if self.fixed is None else None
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
        def capture_done(self,groups,i,c,acc,pose,closed,promise):
            levels=optical[i]["levels"];assert len(levels)==24
            # Sensor normalization occurs after all physical rays have arrived.
            if min(levels)!=max(levels):
                for f in groups:f.result()
                acc/=sum(levels)/(24*levels[0])
            return super().capture_done(groups,i,c,acc,pose,closed,promise)
        def ack(self,t,stamp,actor,frame,body):
            super().ack(t,stamp,actor,frame,body)
            if self.fixed is not None:return
            for packet in self.poll_packets.get(round(t*50),()):
                j=packet.frame_id
                # This is the same copy just read by the motor; all arms publish unmodified RAW.
                arr=np.frombuffer(self.motor_copy[j],dtype="u1").reshape(216,384,3)
                ms=self.photon.exposure_ms(j);center=self.photon.plan[j]["center_s"];start=time.monotonic()
                estimate,mean=policy.observe(arr,ms)
                self.decision_head.accept(j,center,ms,estimate)
                done=time.monotonic()
                self.observed[j]=dict(source=j,exposure_ms=ms,ack_native_s=t,ack_host_s=stamp,copy_end_s=self.live_rows[j]["motor_copy_end_wall_s"],
                    observe_start_s=start,observe_end_s=done,log_estimate=estimate,green_mean=mean)
        def choose(self,lock):
            i=len(self.photon.plan);center=phase.center(i,self.camera_phase_s);now=time.monotonic();j=i-2
            source=self.observed.get(j)
            eligible=source is not None and source["ack_native_s"]<=lock+1e-8 and source["observe_end_s"]<=now
            if self.fixed is not None:
                predicted,trace=self.fixed,None;reason="fixed_without_observer"
            elif i<2:
                predicted,trace=self.decision_head.prepare(i,center,None)
                reason="cold"
            elif eligible:
                predicted,trace=self.decision_head.prepare(i,center,None);reason="previous_own_raw"
            else:predicted,trace=20,None;reason="source_unavailable"
            ms=predicted if self.fixed is None else self.fixed
            row=dict(frame=i,ms=ms,policy_ms=predicted,cutoff_s=lock,center_s=center,requested_history=j,source=(j if eligible else None),
                input_reason=reason,trace=trace,policy_started_host_s=now,policy_completed_host_s=time.monotonic())
            self.choices[i]=row;self.chosen[i]=row
            return ms,"fixed" if self.fixed is not None else "startup-fixed" if i<2 else "observed-light"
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
        witness,optical=stack.enter_context(graded_window(phase.base.WindowCamera,s));nat.main()
    cam,=cameras;nn,=noises
    assert len(linear)==len(post)==len(cam.chosen)==102
    folder=ROOT/"cases"/"-".join((name,branch,arm,kind))
    for file in ("vision/camera.json","controller.json"):
        x=read(folder/file);x.update(restoration="RAW",post_modalities="RAW",shutter_policy=cond["policy"],cadence_hz=30)
        phase.base.write(folder/file,x)
    tile=folder/"vision/photon-tiles.json"
    if tile.is_file():
        v=read(tile);v["mode_independent_rng"]="SeedSequence [289612, scene_seed, frame_index, fixed_noise_stream, exposure_ms, tile_index, kind] PCG64"
        phase.base.write(tile,v)
    phase.base.write(folder/"acquisition-evidence.json",dict(
        sampled_light=optical,noise_stream=D["noise_stream"],gain_law="ms*mean(sampled_light)/8",restoration="RAW",policy=cond["policy"],chosen=cam.chosen,observed=cam.observed,radiance=witness,
        shot_timing=nn.records,post=post,linear_sha256=[hashlib.sha256(a).hexdigest() for i,ms,a in linear],
        model_sha=hashlib.sha256((model_dir/"model.json").read_bytes()).hexdigest(),code_sha=hashlib.sha256((model_dir/"light_policy.py").read_bytes()).hexdigest()))
if __name__=="__main__":
    try:main()
    except BaseException:
        traceback.print_exc();sys.stderr.flush();sys.stdout.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
