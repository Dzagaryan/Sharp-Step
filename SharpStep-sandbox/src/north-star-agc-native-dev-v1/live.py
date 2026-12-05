"""Program shutter and camera white at lock, then simulate counting/ADC, restoration, actual motor-facing receipt."""
import hashlib,importlib.util,json,sys,time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def read(p):return json.loads(p.read_text())
fast=load('shared_archived_core',RUNS/'north-star-acquisition-live-dev-v1/system.py');phase=fast.early.phase_camera
sys.path.insert(0,str(RUNS/'north-star-light-switch-live-v1'));from live_weighted import graded_window
from native_sensor import GainNoise,command,meter
from optimized import filter_rgb_exact
policy_dir=RUNS/'north-star-observed-light-pre-v1';policy=load('old_lp',policy_dir/'light_policy.py');trained=read(policy_dir/'model.json');edges=np.asarray(trained['edges'])
target=read(RUNS/'north-star-photometric-gain-dev-v1/calibration.json')['q90_green'];D=read(ROOT/'design.json')
def main():
    mode,route,branch,arm,kind=sys.argv[1:];row=[route,branch,arm,kind];assert row in D['order'] and mode=='live'
    cond=D['conditions'][arm];spec=next(v for v in D['clips'] if v['clip_id']==route)
    cameras=[];noises=[];linear=[];posts={}
    class Noise(GainNoise):
        def __init__(self,seed,default,mode,*args,**kw):
            assert default==1000
            super().__init__(seed,1000,mode,*args,**kw);noises.append(self)
        def acquire(self,arr,i,ms):
            levels=optical[i]['levels'];assert len(levels)==24 and not arr.flags.writeable
            ch=cameras[0].chosen[i];white=ch['white']
            if ch['ms']!=ms:
                # The gain register is separate and its committed value persists even if the shutter falls back.
                assert cameras[0].programmed[i]['selection']=='missed-programming-fallback'
            dose=float(sum(levels)/24*ms/8)
            linear.append((i,ms,arr));return self.controlled(arr,i,ms,dose,white)
    class Camera(phase.PhaseCamera):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw);cameras.append(self);self.observed={};self.chosen={}
            self.fixed=cond['exposure'];self.photon.kind='photon_raw';self.photon.startup_exposure=20 if self.fixed is None else self.fixed
            lock=float(np.floor((phase.center(0,self.camera_phase_s)-.020)*200+1e-8)/200)
            t=time.monotonic();self.photon.prepare_exposures(lock);end=time.monotonic();assert list(self.photon.plan)==[0];p=self.photon.plan[0]
            self.programmed[0]=dict(native_lock_s=lock,native_called_s=lock,host_prepare_s=t,host_maps_ready_s=end,ms=self.photon.exposure_ms(0),selection=p['selection'],candidate=self.choices[0],before_physics=True)
        def capture_done(self,groups,i,c,acc,pose,closed,promise):
            levels=optical[i]['levels'];assert len(levels)==24
            if min(levels)!=max(levels):
                for f in groups:f.result()
                acc/=sum(levels)/(24*levels[0])
            return super().capture_done(groups,i,c,acc,pose,closed,promise)
        def ack(self,t,stamp,actor,frame,body):
            super().ack(t,stamp,actor,frame,body)
            for packet in self.poll_packets.get(round(t*50),()):
                j=packet.frame_id;post=posts[j];assert post['end_s']<=stamp
                self.observed[j]=dict(source=j,ms=self.photon.exposure_ms(j),white=self.chosen[j]['white'],ack_native_s=t,ack_host_s=stamp,copy_end_s=self.live_rows[j]['motor_copy_end_wall_s'],release_host_s=time.monotonic(),q90=post['q90'],saturated_g=post['saturated_g'],black_g=post['black_g'],log_estimate=post.get('log_estimate'))
        def choose(self,lock):
            i=len(self.photon.plan);c=phase.center(i,self.camera_phase_s);j=i-2;start=time.monotonic()
            source=self.observed.get(j);src=source if source is not None and source['ack_native_s']<=lock+1e-8 and source['release_host_s']<=start else None
            missing='cold' if i<2 else 'source_unavailable' if src is None else 'previous_own_raw'
            if self.fixed is not None:ms=self.fixed
            elif src is None:ms=20
            else:ms=policy.choose(trained['L'][int(np.searchsorted(edges,src['log_estimate']))])
            white=command(src,ms,target)
            prop=dict(frame=i,center_s=c,cutoff_s=lock,ms=ms,white=white,source=j if src else None,input_reason=missing,policy_started_host_s=start,policy_completed_host_s=time.monotonic())
            self.choices[i]=prop;self.chosen[i]=prop
            return ms,'fixed' if self.fixed is not None else ('startup-fixed' if i<2 else 'observed-light')
    def restore(head,job,gyro):
        i=job['index'];raw=job['raw'];ms=head.exposure_ms(i);start=time.monotonic();m=meter(raw);after=time.monotonic()
        post=dict(i=i,ms=ms,start_s=start,meter_end_s=after,**m)
        if arm=='R8':result=raw
        else:
            z,green=policy.observe(raw,ms);mid=time.monotonic()
            result=filter_rgb_exact(raw,np.exp(z),ms);post.update(log_estimate=z,green_mean=green,noise_end_s=mid)
        post['end_s']=time.monotonic();posts[i]=post;return result
    nat=fast.early.native
    with ExitStack() as stack:
        for mod,attr,val in ((phase,'PHASE',D['camera_phase_s']),(nat,'PHASE',D['camera_phase_s']),(nat,'ROOT',ROOT),(nat,'active_phase',fast.early.active_phase),(nat,'PhaseCamera',Camera),(fast.tile_photon_launcher,'TileNoise',Noise),(fast.photon_servo.PhotonServo,'restored_image',restore)):
            stack.enter_context(patch.object(mod,attr,val))
        witness,optical=stack.enter_context(graded_window(phase.base.WindowCamera,spec));nat.main()
    cam,=cameras;nn,=noises;folder=ROOT/'cases'/'-'.join(row)
    assert len(linear)==len(posts)==len(cam.chosen)==102
    for file in ('vision/camera.json','controller.json'):
        v=read(folder/file);v.update(restoration=cond['post'],shutter_policy=cond['policy'],gain_law='previous own RAW i-2',post_modalities='current raw',cadence_hz=30);phase.base.write(folder/file,v)
    phase.base.write(folder/'acquisition-evidence.json',dict(chosen=cam.chosen,observed=cam.observed,post=posts,sampled_light=optical,linear_sha256=[hashlib.sha256(a).hexdigest() for i,ms,a in linear],radiance=witness,shot_timing=nn.records,gain_law='previous own RAW i-2',model_source=policy_dir.name,target_q90=target))
