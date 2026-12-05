"""One real PhysX streaming run with a row-addressed camera and a motor consumer."""
import ctypes
import sys,time
from collections import deque
from pathlib import Path
from threading import Lock
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import camera as source

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'four-stage-sensor-streams-v1'))
from streams import DIMS,coefficients,predict_received
H,W=216,384
Y,X=np.indices((H,W),dtype='f4')
ROW_PHASE=(np.arange(H)+.5)/H-.5
QUADRATURE=(np.arange(8)+.5)/8-.5
CHANNELS=('imu','enc','contact')
now=time.monotonic

def flow(twist,lens):
    vx,vy,vz,wx,wy,wz=twist
    f,fy,cx,cy=lens
    x=(X-cx)/f;y=(Y-cy)/fy
    cross=-wy*y+wz*x
    u=f*((vy+x*vx)/2.+wz+wx*y+x*cross)
    v=fy*((vz+y*vx)/2.-wx*x-wy+y*cross)
    return u.astype('f4'),v.astype('f4')

def sample_rgb(rgb,mx,my):
    return cv2.remap(rgb,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)

def restore(raw,twist,lens,ms,white,readout_s):
    u,v=flow(twist,lens)
    # Inverse mapping: solve row time at the *source* row.
    dt=(((Y+.5)/H-.5)*readout_s)/(1.-v*readout_s/H)
    warped=sample_rgb(raw,X+u*dt,Y+v*dt)
    base=source.filter_rgb_exact(warped,white*8/ms,ms)
    # Two-point Gauss exposure convolution followed by one residual inverse step.
    du=u*(ms*.001/np.sqrt(12.));dv=v*(ms*.001/np.sqrt(12.))
    du=du.astype('f4');dv=dv.astype('f4')
    minus=sample_rgb(base,X-du,Y-dv)
    plus=sample_rgb(base,X+du,Y+dv)
    reblur=(minus.astype('f4')+plus)*.5
    enhanced=np.rint(np.clip(base+.65*(base.astype('f4')-reblur),0,255)).astype('u1')
    return warped,enhanced

class Camera(source.Camera):
    def __init__(self,d,route,arm,out):
        self.mode=arm.split('-')[0]
        name=arm.split('-')[-1] if '-' in arm else 'fast'
        self.rates,self.delays=d['sensor_profiles'][name]
        self.readout=d['readout_ms']*.001
        self.buffers={k:deque(maxlen=130) for k in DIMS}
        self.guard=Lock()
        self.w=coefficients()
        self.poster=source.bind_pool([11])
        self.rows=ctypes.CDLL(str(HERE/'row.so')).rows
        self.rows.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*7
        self.rows.restype=None
        super().__init__(d,route,'base8',out)
        if self.mode=='A':del self.telemetry
        else:self.telemetry=self.receive

    def issued(self,t,cmd,target):
        super().issued(t,cmd,target)
        h=self.current[0]
        with self.guard:
            self.buffers['body'].append((t,h,cmd.copy()))
            self.buffers['target'].append((t,h,target.copy()))

    def receive(self,t,gyro,acc,q,dq,contacts):
        native_tick=round(t*200)
        with self.guard:
            host=now()
            for j,(key,rate,delay) in enumerate(zip(CHANNELS,self.rates,self.delays)):
                step=200//rate
                if native_tick%step!=(step//2)*self.route['phase']:continue
                value=(np.r_[gyro,acc] if j==0 else np.r_[q,dq] if j==1 else contacts.copy())
                self.buffers[key].append((t,host,value))

    def snapshot(self,ready,epoch):
        streams={};latest={}
        keys=('body','target') if self.mode=='A' else DIMS.keys()
        with self.guard:
            rows={k:list(self.buffers[k])[-95:] for k in keys}
        for key,entries in rows.items():
            if not entries:continue
            ts,hs,values=zip(*entries)
            t=np.array(ts)
            delay=self.delays[CHANNELS.index(key)]*.001 if key in CHANNELS else 0.
            h=np.maximum(np.asarray(hs)-self.epoch,t)+delay
            acceptable=np.searchsorted(h,ready,side='right')
            if not acceptable:continue
            streams[key]=(t[:acceptable],h[:acceptable],np.asarray(values[:acceptable]))
            latest[key]=[float(t[acceptable-1]),float(h[acceptable-1])]
        return predict_received(self.mode,ready,epoch,streams,self.w),latest

    def prepare(self,i,lock):
        host=now()
        center=(i+.5)/30+self.route['camera_phase_ms']*.001
        if self.epoch is None and self.route['camera_phase_ms']>0:
            return  # First PRE will occur on its registered native tick.
        if self.epoch is None:
            twist=np.zeros(6);latest={};src=None
        else:
            twist,latest=self.snapshot(host-self.epoch,center)
            src=self.observed.get(i-2)
            if src and (src['ack_native_s']>lock+1e-9 or src['available_host']>host):src=None
        # Worst image velocity on a fixed 3x3 grid at a nominal 2 m depth.
        # Prevent anticipated smear over ~1.3 px; low-light history raises budget.
        u,v=flow(twist,(self.d['wide_fx_px'],self.d['wide_fx_px'],self.d['cx_px'],self.d['cy_px']))
        speed=float(np.max(np.hypot(u[::100,::180],v[::100,::180])))
        budget=1.75 if src and src['log_estimate']<6.0 else 1.3
        limit=1000*budget/max(1.,speed)
        ms=8  # Fixed for all arms and all optical phases.
        self.noise.prepare(i,ms)
        times=center+ROW_PHASE[:,None]*self.readout+QUADRATURE[None,:]*ms*.001
        end=center+ROW_PHASE[-1]*self.readout+ms*.0005
        begin=center+ROW_PHASE[0]*self.readout-ms*.0005
        self.P.append(dict(i=i,c=center,lock=lock,ms=ms,times=times,end=end,begin=begin,choose_host=host,source=src,
                           pre_twist=twist.tolist(),pre_packets=latest,speed=speed,prepare_done=now()))

    def exposure(self,a,t,poses,objects):
        view=self.view;indices=a['times'].ravel()
        ticks,p,q=map(np.array,zip(*poses,strict=True))
        assert min(indices)>=ticks[0]-1e-10 and max(indices)<=ticks[-1]+1e-10
        indices=np.clip(indices,ticks[0],ticks[-1])
        p=np.ascontiguousarray(np.column_stack([np.interp(indices,ticks,col) for col in p.T]))
        r=np.ascontiguousarray(Slerp(ticks,Rotation.from_quat(q[:,[1,2,3,0]]))(indices).as_matrix())
        objts,xyz=map(np.asarray,zip(*objects,strict=True))
        obj=np.column_stack([np.interp(indices,objts,col) for col in xyz.T])
        boxes=np.broadcast_to(view.boxes,(len(indices),3,6)).copy()
        boxes[:,0,:3]=obj-self.half;boxes[:,0,3:]=obj+self.half
        linear=np.zeros((H,W,3),'f8')
        args=[v.ctypes.data for v in (view.lens,p,r,view.bounds,boxes,view.atlas,linear)]
        fs=[self.pool.submit(self.rows,j*36,(j+1)*36,H,W,8,view.atlas.shape[1],*args) for j in range(6)]
        for f in fs:f.result()
        linear/=8.;rendered=now();ms=a['ms'];i=a['i']
        raw=self.noise.capture(linear,i,ms,1000*ms/8.)
        return raw,linear,rendered,now()

    def has_future(self,end):
        with self.guard:
            for k,delay in zip(CHANNELS,self.delays):
                seen=False
                for t,h,_ in reversed(self.buffers[k]):
                    if t<end-1.e-10:break
                    if max(h-self.epoch,t)+delay*.001<=now()-self.epoch:
                        seen=True
                        break
                if not seen:return False
        return True

    def post(self,a,t,job):
        raw,linear,rendered,raw_host=job.result()
        start=now();end=a['end']
        timeout=False
        if self.mode=='V':
            deadline=self.epoch+end+.025
            while not self.has_future(end):
                if now()>=deadline:
                    timeout=True;break
                time.sleep(.0002)
        # B/A freeze at raw arrival even when their worker was briefly occupied.
        h=now() if self.mode=='V' else raw_host
        twist,latest=self.snapshot(h-self.epoch,a['c'])
        estimated=now();ms=a['ms'];i=a['i'];white=self.noise.whites[i]
        warped,rgb=restore(raw,twist,self.view.lens,ms,white,self.readout);filtered=now()
        packet=rgb.tobytes()
        estimate,green=source.observe(raw,ms);ready=now()
        return dict(raw=raw,packet=packet,linear=linear,warp=warped,frame=i,center_s=a['c'],exposure_ms=ms,
                    closed_native_s=t,last_row_end_s=end,first_row_start_s=a['begin'],lock_s=a['lock'],
                    pre_twist=a['pre_twist'],pre_packets=a['pre_packets'],pre_speed_px_s=a['speed'],post_twist=twist.tolist(),post_packets=latest,
                    choose_host=a['choose_host'],prepare_done=a['prepare_done'],source=a['source'],levels=[1000],rendered_host=rendered,
                    raw_host=raw_host,post_started=start,post_cut_host=h,estimated_host=estimated,timeout=timeout,
                    observe_host=ready,filter_host=filtered,ready_host=ready,log_estimate=estimate,green=green,white=white)

    def sample(self,t,pos,q,gyro):
        if self.world is None:
            self.world=source.World(self.env,self.d,self.route,self.arm)
            self.view=source.make_view(self.d,self.route['scene_seed']);self.view.lens[:2]=self.d['wide_fx_px']
            self.half=np.array(self.d['size'])/2;self.epoch=now()-t
        delay=self.epoch+t-now()
        if delay>0:time.sleep(delay)
        self.tick.append(t);self.clock.append(now());self.world.read_and_advance(t);self.poses.append((t,pos,q))
        i=len(self.P)
        if i<self.d['frames']:
            lock=np.floor(((i+.5)/30+self.route['camera_phase_ms']*.001-.020)*200+1e-8)/200
            if t>=lock-1e-10:self.prepare(i,float(lock))
        i=self.captured
        if i>=len(self.P):return
        a=self.P[i]
        if t<a['end']-1e-10:return
        objects=[(x[0],x[1]) for x in self.world.rows[-16:]]
        job=self.finisher.submit(self.exposure,a,t,list(self.poses),objects)
        self.jobs[i]=self.poster.submit(self.post,a,t,job);self.captured+=1

    def finish(self):
        self.poster.shutdown()
        vision=self.out/'vision';vision.mkdir(exist_ok=True)
        np.save(vision/'warp.npy',np.stack([self.jobs[i].result().pop('warp') for i in range(72)]))
        super().finish()
