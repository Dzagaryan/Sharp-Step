"""Progressive rolling-shutter rendering gated on actual native callbacks."""
import time
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from live_camera import Camera as Parent,source,ROW_PHASE,QUADRATURE
from adc import converter,display
now=time.monotonic
H,W,N=216,384,8


class Camera(Parent):
    def __init__(self,d,route,arm,out):
        self.scheduler=arm
        super().__init__(d,route,'B-fast',out)
        self.pool.shutdown();self.finisher.shutdown()
        self.pool=source.bind_pool([25,26,27]);self.finisher=source.bind_pool([24])
        self.stream_events={}
        converter()

    def prepare(self,i,lock):
        host=now();center=(i+.5)/30+self.route['camera_phase_ms']*.001;ms=self.d['fixed_ms']
        if self.epoch is None and self.route['camera_phase_ms']>0:
            return
        if self.epoch is None:twist=np.zeros(6);packets={}
        else:twist,packets=self.snapshot(host-self.epoch,center)
        self.noise.prepare(i,ms)
        times=center+ROW_PHASE[:,None]*self.readout+QUADRATURE[None,:]*ms*.001
        begin=center+ROW_PHASE[0]*self.readout-ms*.0005
        ends=center+ROW_PHASE*self.readout+ms*.0005
        self.P.append(dict(i=i,c=center,lock=lock,ms=ms,times=times,end=float(ends[-1]),begin=float(begin),
             choose_host=host,source=None,pre_twist=twist.tolist(),pre_packets=packets,speed=0.,prepare_done=now(),
             tile_ends=[float(ends[hi-1]) for _,hi in self.noise.ranges],futures=[],marks=[]))

    def tile(self,a,n,state,targets,kick_host,observed_tick):
        lo,hi=self.noise.ranges[n];view=self.view
        begin=now();u=a['times'][lo:hi].ravel()
        ticks,p,q=map(np.asarray,zip(*state,strict=True))
        obj_t,obj=map(np.asarray,zip(*targets,strict=True))
        assert ticks[-1]==obj_t[-1]==observed_tick and min(u)>=ticks[0]-1.e-10 and max(u)<=ticks[-1]+1e-10
        assert observed_tick+1e-10>=a['tile_ends'][n] and begin>=kick_host
        p=np.column_stack([np.interp(u,ticks,v) for v in p.T])
        r=Slerp(ticks,Rotation.from_quat(q[:,[1,2,3,0]]))(u).as_matrix()
        xyz=np.column_stack([np.interp(u,obj_t,v) for v in obj.T])
        box=np.broadcast_to(view.boxes,(len(u),3,6)).copy()
        box[:,0,:3]=xyz-self.half;box[:,0,3:]=xyz+self.half
        sl=slice(lo*N,hi*N);a['p'][sl]=p;a['r'][sl]=r;a['box'][sl]=box
        arrays=(view.lens,a['p'],a['r'],view.bounds,a['box'],view.atlas,a['lin'])
        self.rows(lo,hi,H,W,N,view.atlas.shape[1],*(v.ctypes.data for v in arrays))
        radiance=a['lin'][lo:hi];radiance/=N;rend=now()
        inputs,pre0,pre1=a['noise_future'].result();rnd,draws=inputs[n]
        f,gamma,fac=converter();dose=1000.*a['ms']/8
        dest=a['code'][lo:hi]
        used=f(radiance.ctypes.data,rnd.ctypes.data,draws.ctypes.data,rnd.size,draws.size,dose,fac.ctypes.data,fac.size,gamma,dest.ctypes.data,None)
        if used<0:
            counts=self.noise.rng(a['i'],n,a['ms'],1).poisson(dose*radiance)
            dest[:]=np.rint(np.clip(np.minimum(counts,16383)+rnd,0,16383)).astype('u2')
        return dict(tile=n,sim_end=a['tile_ends'][n],observed_sim=observed_tick,source_max=float(ticks[-1]),sample_last=float(u.max()),kick=kick_host,
                    begin=begin,render=rend,adc=now(),fallback=int(used<0))

    def finish_raw(self,a):
        marks=[j.result() for j in a['futures']]
        i=a['i'];codes=a.pop('code');linear=a.pop('lin')
        raw,white=display(codes);end=now()
        self.noise.adc_cache[i]=codes;self.noise.whites[i]=white
        self.noise.records[i]=dict(white=white,dose=1000.*a['ms']/8,fallback_tiles=sum(m['fallback'] for m in marks))
        self.stream_events[i]=marks
        for key in ('p','r','box','noise_future'):a.pop(key)
        a['futures'].clear()
        return raw,linear,max(m['render'] for m in marks),end

    def sample(self,t,pos,q,gyro):
        if self.scheduler=='B-late':return super().sample(t,pos,q,gyro)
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
            if t>=lock-1.e-10:self.prepare(i,float(lock))
        i=self.captured
        if i>=len(self.P):return
        a=self.P[i];n=len(a['futures'])
        if t<a['tile_ends'][n]-1e-10:return
        if n==0:
            a.update(lin=np.zeros((H,W,3),'f8'),code=np.empty((H,W,3),'u2'),p=np.empty((H*N,3)),
                     r=np.empty((H*N,3,3)),box=np.empty((H*N,3,6)),noise_future=self.noise.pregenerated.pop(i))
        state=list(self.poses);targets=[(v[0],v[1]) for v in self.world.rows[-16:]]
        while n<6 and t>=a['tile_ends'][n]-1e-10:
            a['futures'].append(self.pool.submit(self.tile,a,n,state,targets,now(),t));n+=1
        if n==6:
            job=self.finisher.submit(self.finish_raw,a)
            self.jobs[i]=self.poster.submit(self.post,a,t,job);self.captured+=1

    def finish(self):
        super().finish()
        source.write(self.out/'row-events.json',self.stream_events)
