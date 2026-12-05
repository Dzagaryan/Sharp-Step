"""Порядок физического чтения, готовности частичного RGB и его использования на приводе."""
import sys,os,json,hashlib,traceback,importlib.util
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;BASE=H.parent/'north-star-wide-adc-servo-integration-dev-v1'
sys.path.insert(0,str(BASE))
import camera as base
from roi import band,detect,ff,predict,filter_rgb_exact,marker
from bus import PlanBus
now=base.now
def load_original():
    spec=importlib.util.spec_from_file_location('original_native',BASE/'native.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
class Camera(base.Camera):
    def __init__(self,d,route,arm,out):
        self.mode=arm;self.bus=PlanBus(route['packets']);self.positions=[];self.sensors=[]
        self.full={};self.early={};self.pre=[];self.monitor=0
        clean={k:v for k,v in route.items() if k!='packets'}
        super().__init__(d,clean,'base8',out)
    def prepare(self,i,lock):
        super().prepare(i,lock)
        start=now();sensed=[(t,v) for t,h,v in self.sensors if t<=lock+1e-10 and h<=start]
        packets=[p for p in self.bus.received['observer'] if p['received_native']<=lock+1e-10 and p['received_host']<=start]
        hist=[(j,x) for j,x,t,h in self.positions if t<=lock+1e-10 and h<=start]
        mode='S' if self.mode=='F' else self.mode
        spec=predict(i,lock,mode,hist,sensed if mode in ('P','S') else [],packets if mode in ('P','C') else [])
        self.P[-1]['roi']=spec
        self.pre.append(dict(i=i,lock=lock,start=start,end=now(),**spec))
    def sample(self,t,pos,q,gyro):
        self.bus.advance(t);self.sensors.append((t,now(),float(gyro[2])))
        super().sample(t,pos,q,gyro)
    def complete(self,a,t):
        for f in a['futures']:f.result()
        rendered=now();levels=a['levels'];ms=a['ms'];i=a['i']
        if min(levels)!=max(levels):a['sum']/=sum(levels)/(24*levels[0])
        linear=a.pop('sum');linear/=24.
        raw=self.noise.capture(linear,i,ms,sum(levels)/24*ms/8);start=now();white=self.noise.whites[i]
        left,right=a['roi']['left'],a['roi']['right']
        roi_marker=None;roi_done=None;roi_sha=None;roi_published=None
        if self.mode=='F':rgb=filter_rgb_exact(raw,white,8)
        else:
            patch=band(raw,white,left,right);roi_done=now()
            roi_marker=detect(patch,left)
            if roi_marker is not None:
                roi_published=now()
                self.early[i]=(roi_published,roi_marker,patch,left,right)
            pieces=[]
            if left:pieces.append(band(raw,white,0,left))
            pieces.append(patch)
            if right<384:pieces.append(band(raw,white,right,384))
            rgb=np.concatenate(pieces,axis=1)
        filtered=now();packet=rgb.tobytes();ready=now()
        point=marker(rgb);point=list(point) if point is not None else None;published=now()
        self.full[i]=(published,point,rgb,0,384)
        if self.mode!='F':roi_sha=hashlib.sha256(patch).hexdigest()
        estimate,green=base.observe(raw,ms);observed=now()
        return dict(raw=raw,packet=packet,linear=linear,frame=i,center_s=a['c'],exposure_ms=ms,closed_native_s=t,lock_s=a['lock'],choose_host=a['choose_host'],source=None,levels=levels,rendered_host=rendered,post_started=start,observe_host=observed,filter_host=filtered,ready_host=ready,log_estimate=estimate,green=green,white=white,roi_marker=roi_marker,roi_ready=roi_done,roi_published=roi_published,roi_sha=roi_sha,full_published=published,full_marker=point)
    def steer(self,t,default):
        k=round(t*50);call=now();mon=[];ready=[];selected_message=None
        while self.monitor in self.full and self.full[self.monitor][0]<=call:
            j=self.monitor;self.rgb.append((j,self.full[j][2]));mon.append(j);self.monitor+=1
        while True:
            j=self.published
            if j in self.full and self.full[j][0]<=call:kind='full';msg=self.full[j]
            elif j in self.early and self.early[j][0]<=call:kind='roi';msg=self.early[j]
            else:break
            ready.append(j);selected_message=(kind,msg);self.published+=1
        i=None;target=None;src=None;issued=None;span=None;img=None
        if selected_message:
            i=ready[-1];src,(issued,target,img,l,r)=selected_message;span=[l,r]
            if target is not None:self.yaw=float(np.clip(-2.4*((target[0]-self.d['cx_px'])/self.d['wide_fx_px']-self.d['angular_reference_tangent']),-.7,.7))
        motion=[p for p in self.bus.received['motor'] if p['received_host']<=call and p['received_native']<=t+1e-10]
        plan=ff(motion,t);yaw=float(np.clip(plan+self.yaw,-1.,1.))
        self.pending[k]=(dict(tick=k,sim=t,poll_host=call,selected=i,released=ready,monitor=mon,marker=target,ordinary=self.yaw,plan_yaw=plan,plan_sequences=[p['seq'] for p in motion],yaw=yaw,source=src,source_published=issued,span=span),img)
        return yaw
    def applied(self,t,yaw,raw):
        stamp=now();entry,img=self.pending.pop(round(t*50));issued,body,joint=self.current
        assert abs(yaw-entry['yaw'])<1e-7
        self.motor.append(dict(entry,issued_host=issued,applied_host=stamp,payload_sha=hashlib.sha256(img).hexdigest() if img is not None else None))
        self.act.append(raw.copy());self.cmd.append(body);self.joint.append(joint)
        if entry['marker'] is not None:self.positions.append((entry['selected'],entry['marker'][0],t,stamp))
    def finish(self):
        super().finish()
        base.write(self.out/'wire.json',dict(sent=self.bus.sent,received=self.bus.received,sensors=self.sensors,pre=self.pre))
        self.bus.close()
if __name__=='__main__':
    try:
        native=load_original();native.ROOT=H;native.Camera=Camera;native.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stderr.flush();sys.stdout.flush();os._exit(1)
    sys.stderr.flush();sys.stdout.flush();os._exit(0)
