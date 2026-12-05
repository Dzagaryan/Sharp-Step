"""Render all eligible shutter taps only after the real physics observation in this callback."""
import ctypes
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Slerp,Rotation
from row_camera import Camera as Rows, H,W,N,source,ROW_PHASE,QUADRATURE
from adc import converter,display
HERE=Path(__file__).resolve().parent
raw_kernel=ctypes.CDLL(str(HERE.parent/'four-stage-subframe-ready-v1/partial.so')).partial_rows
P=ctypes.c_void_p
raw_kernel.argtypes=[ctypes.c_int,P,ctypes.c_int,ctypes.c_int,ctypes.c_int]+[P]*7
raw_kernel.restype=None
now=time.monotonic
cpu=time.thread_time_ns
OWNER=np.arange(H*N)//N//36%3


class Camera(Rows):
    def __init__(self,d,route,arm,out):
        self.branch=arm;self.cost={};self.tap_logs={};self.process0=None;self.process1=None
        super().__init__(d,route,'B-rows',out)
        self.lanes=[source.bind_pool([i]) for i in (25,26,27)] if arm=='B-partial' else []

    def prepare(self,i,lock):
        tick=cpu();host=now();ms=self.d['fixed_ms'];center=(i+.5)/30+self.route['camera_phase_ms']*.001
        if self.epoch is None:twist=np.zeros(6);packets={}
        else:twist,packets=self.snapshot(host-self.epoch,center)
        self.noise.prepare(i,ms)
        times=center+ROW_PHASE[:,None]*self.readout+QUADRATURE[None,:]*ms*.001
        ends=center+ROW_PHASE*self.readout+ms*.0005
        tile_ends=[float(ends[hi-1]) for _,hi in self.noise.ranges]
        a=dict(i=i,c=center,lock=lock,ms=ms,times=times,end=float(ends[-1]),begin=float(center+ROW_PHASE[0]*self.readout-ms*.0005),
               choose_host=host,source=None,pre_twist=twist.tolist(),pre_packets=packets,speed=0.,
               tile_ends=tile_ends,futures=[],marks=[],submit_cpu=0,prep_cpu=0)
        if self.branch=='B-partial':
            gate=np.ceil((times.ravel()-1e-11)*200).astype(int)
            final=np.ceil((np.asarray(tile_ends)-1e-11)*200).astype(int)
            plan={}
            for nt in sorted(set(gate.tolist())|set(final.tolist())):
                plan[nt]=[(lane,np.flatnonzero((gate==nt)&(OWNER==lane)),np.flatnonzero((final==nt)&(np.arange(6)%3==lane))) for lane in range(3)]
            a.update(plan=plan,dose_jobs=[],last_plan=None,cap_marks=[])
        a['prepare_done']=now();a['prep_cpu']=(cpu()-tick)/1e6;self.P.append(a)

    def tile(self,*args):
        start=cpu();row=super().tile(*args);row['work_cpu_ms']=(cpu()-start)/1e6
        return row

    def dose(self,a,ix,state,target,t,kick):
        beg=now();tick=cpu();u=a['times'].ravel()[ix]
        ts,p,q=map(np.asarray,zip(*state,strict=True));ot,obj=map(np.asarray,zip(*target,strict=True))
        assert ts[-1]==ot[-1]==t and u.max()<=t+1e-10 and u.min()>=ts[0]-1e-10
        pos=np.column_stack([np.interp(u,ts,col) for col in p.T]);rot=Slerp(ts,Rotation.from_quat(q[:,[1,2,3,0]]))(u).as_matrix()
        xyz=np.column_stack([np.interp(u,ot,col) for col in obj.T])
        boxes=np.broadcast_to(self.view.boxes,(len(u),3,6)).copy();boxes[:,0,:3]=xyz-self.half;boxes[:,0,3:]=xyz+self.half
        yy=np.ascontiguousarray(ix//N,dtype='i4');v=self.view
        arrays=(v.lens,pos,rot,v.bounds,boxes,v.atlas,a['lin'])
        raw_kernel(len(ix),yy.ctypes.data,H,W,v.atlas.shape[1],*(x.ctypes.data for x in arrays))
        return dict(n=len(ix),first=float(u.min()),last=float(u.max()),tick=t,kick=kick,begin=beg,finish=now(),cpu_ms=(cpu()-tick)/1e6,
                    index_sum=int(ix.sum()),indices_sha=source.digest(ix))

    def capture(self,a,n,t,kick):
        begin=now();tick=cpu();lo,hi=self.noise.ranges[n];lin=a['lin'][lo:hi];lin/=N;render=now()
        assert t+1e-10>=a['tile_ends'][n]
        inputs,_,_=a['noise_future'].result();rnd,draws=inputs[n];f,gamma,fac=converter();dest=a['code'][lo:hi]
        dose=1000.*a['ms']/8;used=f(lin.ctypes.data,rnd.ctypes.data,draws.ctypes.data,rnd.size,draws.size,dose,
                                       fac.ctypes.data,fac.size,gamma,dest.ctypes.data,None)
        if used<0:
            counts=self.noise.rng(a['i'],n,a['ms'],1).poisson(dose*lin)
            dest[:]=np.rint(np.clip(np.minimum(counts,16383)+rnd,0,16383)).astype('u2')
        return dict(tile=n,sim_end=a['tile_ends'][n],source_max=t,observed_sim=t,sample_last=float(a['times'][hi-1,-1]),
                    kick=kick,begin=begin,render=render,adc=now(),fallback=int(used<0),work_cpu_ms=(cpu()-tick)/1e6)

    def finish_raw(self,a):
        if self.branch=='B-rows':
            output=super().finish_raw(a);marks=self.stream_events[a['i']]
            self.cost[a['i']]=dict(worker=sum(m['work_cpu_ms'] for m in marks),main_dispatch=a['submit_cpu'],pre=a['prep_cpu'])
            return output
        jobs=[f.result() for f in a['dose_jobs']];marks=sorted([f.result() for f in a['futures']],key=lambda m:m['tile'])
        assert sum(v['n'] for v in jobs)==H*N and sum(v['index_sum'] for v in jobs)==H*N*(H*N-1)//2
        codes=a.pop('code');lin=a.pop('lin');rgb,white=display(codes);end=now();i=a['i']
        self.noise.adc_cache[i]=codes;self.noise.whites[i]=white
        self.noise.records[i]=dict(white=white,dose=1000.*a['ms']/8,fallback_tiles=sum(m['fallback'] for m in marks))
        self.stream_events[i]=marks;self.tap_logs[i]=jobs
        self.cost[i]=dict(worker=sum(m['work_cpu_ms'] for m in marks)+sum(j['cpu_ms'] for j in jobs),main_dispatch=a['submit_cpu'],pre=a['prep_cpu'])
        a['futures'].clear();a['dose_jobs'].clear();a.pop('noise_future')
        return rgb,lin,max(m['render'] for m in marks),end

    def dispatch(self,a,t):
        nt=round(t*200);i=a['i'];start=cpu()
        if self.branch=='B-rows':
            n=len(a['futures'])
            if t<a['tile_ends'][n]-1e-10:return False
            if n==0:
                a.update(lin=np.zeros((H,W,3),'f8'),code=np.empty((H,W,3),'u2'),p=np.empty((H*N,3)),r=np.empty((H*N,3,3)),
                         box=np.empty((H*N,3,6)),noise_future=self.noise.pregenerated.pop(i))
            state=list(self.poses);obj=[(v[0],v[1]) for v in self.world.rows[-16:]]
            while n<6 and t>=a['tile_ends'][n]-1e-10:
                a['futures'].append(self.pool.submit(self.tile,a,n,state,obj,now(),t));n+=1
            complete=n==6
        else:
            if nt not in a['plan']:return False
            if 'lin' not in a:a.update(lin=np.zeros((H,W,3),'f8'),code=np.empty((H,W,3),'u2'),noise_future=self.noise.pregenerated.pop(i))
            state=list(self.poses);obj=[(v[0],v[1]) for v in self.world.rows[-16:]]
            for lane,ix,tiles in a['plan'][nt]:
                if len(ix):a['dose_jobs'].append(self.lanes[lane].submit(self.dose,a,ix,state,obj,t,now()))
                for n in tiles:a['futures'].append(self.lanes[lane].submit(self.capture,a,int(n),t,now()))
            complete=len(a['futures'])==6
        a['submit_cpu']+=(cpu()-start)/1e6
        return complete

    def sample(self,t,pos,q,gyro):
        if self.world is None:
            self.world=source.World(self.env,self.d,self.route,self.arm);self.view=source.make_view(self.d,self.route['scene_seed'])
            self.view.lens[:2]=self.d['wide_fx_px'];self.half=np.array(self.d['size'])/2
            self.epoch=now()-t;self.process0=time.process_time()
        delay=self.epoch+t-now()
        if delay>0:time.sleep(delay)
        self.tick.append(t);self.clock.append(now());self.world.read_and_advance(t);self.poses.append((t,pos,q))
        i=len(self.P);phase=self.route['camera_phase_ms']*.001
        if i<self.d['frames']:
            lock=np.floor(((i+.5)/30+phase-.020)*200+1e-8)/200
            if t>=lock-1e-10:self.prepare(i,float(lock))
        i=self.captured
        if i<len(self.P) and self.dispatch(self.P[i],t):
            a=self.P[i];job=self.finisher.submit(self.finish_raw,a)
            self.jobs[i]=self.poster.submit(self.post,a,t,job);self.captured+=1
        self.process1=time.process_time()

    def finish(self):
        super().finish()
        for lane in self.lanes:lane.shutdown()
        source.write(self.out/'work.json',dict(frames=self.cost,process_during_physics_s=self.process1-self.process0))
        source.write(self.out/'tap-events.json',self.tap_logs)
