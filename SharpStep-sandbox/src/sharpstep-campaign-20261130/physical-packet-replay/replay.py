import bisect
import multiprocessing as mp
import os
import struct
import sys
import threading
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from common import HERE,SPEC,meta,group_name,write,yaw
# common imports archived modules that use generic filenames. Resolve our front end explicitly.
from importlib.util import spec_from_file_location,module_from_spec
vspec=spec_from_file_location('packet_front',HERE/'vision.py')
vision=module_from_spec(vspec);vspec.loader.exec_module(vision)

# chunk, tick, arm, revision, target ID, source frame, absolute archived target,
# absolute monotonic deadline, 2 pixel coords, row-predicted 2 coords, 3-dof base twist.
WIRE=struct.Struct('<IIBBiidQ7d')
ARMS=['hold','visual','gyro']

class Prefix:
    def __init__(self,m,t):
        self.time=m['bt']
        self.w=m['bw']
        self.axes=m['axes']
        self.K=m['K'];self.Ki=np.linalg.inv(self.K);self.D=m['D']
        self.row=m['row'];self.center=m['center']
        self.start=np.searchsorted(self.time,t-.1,'right')-1
        self.Q=[np.eye(3)]
        self.last=self.start

    def progress(self,cap):
        end=np.searchsorted(self.time,cap,'right')-1
        if end>self.last:
            a,b=self.last,end
            rate=self.w[a:b]@self.axes.T
            dt=np.diff(self.time[a:b+1])
            if (dt<=0).any() or (dt>.012).any():raise ValueError('gyro gap')
            inc=Rotation.from_rotvec(rate*dt[:,None]).as_matrix()
            for step in inc:self.Q.append(self.Q[-1]@step)
            self.last=end

    def at(self,t):
        idx=min(self.last,np.searchsorted(self.time,t,'right')-1)
        assert idx>=self.start
        delta=self.time[idx]
        return self.Q[idx-self.start]@Rotation.from_rotvec((self.axes@self.w[idx])*(t-delta)).as_matrix()

    def warp(self,p,t,T):
        q=np.array(p,float)
        if self.D is None:
            ray=self.Ki@np.r_[q,1.]
        else:
            ray=np.r_[cv2.fisheye.undistortPoints(q.reshape(1,1,2),self.K,self.D).ravel(),1.]
        world=self.at(t+self.row*(q[1]-self.center))@ray
        def project(tar):
            r=self.at(tar).T@world
            if self.D is None:
                uv=self.K@r
                return uv[:2]/uv[2]
            return cv2.fisheye.projectPoints(r.reshape(1,1,3),np.zeros(3),np.zeros(3),self.K,self.D)[0].ravel()
        actual=project(T)
        row=actual
        if self.row:
            for _ in range(2):row=project(T+self.row*(row[1]-self.center))
        return actual,row

def sink(cx,out):
    os.sched_setaffinity(0,{27})
    rows=[]
    cx.send_bytes(b'READY')
    while True:
        msg=cx.recv_bytes()
        received=time.monotonic_ns()
        if not msg:break
        assert len(msg)==WIRE.size
        chunk,tick,arm,rev,ident,frame,T,due,x,y,rx,ry,vx,vy,wz=WIRE.unpack(msg)
        assert min(chunk,tick,ident,frame)>=0 and arm<3 and rev<2 and vx==vy==0 and abs(wz)<=.6
        rows.append([tick,arm,rev,ident,frame,T,received-due,x,y,rx,ry,wz])
    write(out,rows)
    cx.send_bytes(b'CLOSED')

def run(tag,mode,j,chunk,only=None,output_dir=None):
    os.sched_setaffinity(0,{26})
    cv2.setNumThreads(1)
    m=meta(tag);t0=float(m['cam'][j])
    warm,duration=(.15,.6) if tag=='go' else (.20,1.)
    if mode in ('actualROI','actualAreaLong','replay50ROI'):duration=2.
    if mode in ('actual','actualLuma','actualBGRnew','actualLumaNew','actualQueue','actualLumaNew2','actualROI','actualAreaLong'):
        ticks=m['ticks'][(m['ticks']>=t0+warm)&(m['ticks']<t0+warm+duration)]
        leads=[.004,.001]
    else:
        ticks=t0+warm+np.arange(round(duration/.02))*.02
        leads=[.010,.0025]
    events=sorted((T-lead,i,rev) for i,T in enumerate(ticks) for rev,lead in enumerate(leads))
    g=group_name(tag,mode,j)
    folder=HERE/'runs'/g if only is None else HERE/'isolated'/(g+'_'+ARMS[only])
    if output_dir is not None:
        folder=output_dir
    folder.mkdir(parents=True,exist_ok=True)
    fc,fw=mp.Pipe();sc,sw=mp.Pipe();ctx=mp.get_context('fork')
    # Only expose camera inputs to the image process. The scorer runs after IPC files are closed.
    vm={k:m[k] for k in ['cam','size','maps','row']}
    visual_mode={'actualBGRnew':'actual','actualLumaNew':'actualLuma','actualLumaNew2':'actualLuma','actualROI':'singleROI','replay50ROI':'singleROI','actualAreaLong':'actualLuma'}.get(mode,mode)
    fp=ctx.Process(target=vision.frontend,args=(fw,tag,visual_mode,j,vm,warm+duration+.03))
    sp=ctx.Process(target=sink,args=(sw,folder/'received.json'));fp.start();sp.start()
    assert fc.recv()==('ready',) and sc.recv_bytes()==b'READY'
    zero=time.monotonic_ns()+30000000
    fc.send(zero)
    frames=[];skip=[];ready=[]
    def reader():
        while True:
            val=fc.recv()
            received=time.monotonic_ns()
            if val[0]=='done':break
            if val[0]=='skip':skip.append(val[1:]);continue
            assert val[0]=='frame'
            frames.append([*val[1:],(received-zero)*1e-9+t0]);ready.append(received)
    thread=threading.Thread(target=reader);thread.start()
    gyro=Prefix(m,t0);work=[]
    for cap,i,rev in events:
        T=float(ticks[i]);cap_ns=zero+round((cap-t0)*1e9);due=zero+round((T-t0)*1e9)
        vision.pause_until(cap_ns)
        start=time.monotonic_ns()
        idx=bisect.bisect_right(ready,cap_ns)-1
        if only is None or only==2:
            gyro.progress(cap)
            assert gyro.time[gyro.last]<=cap
        if idx<0 or frames[idx][2]<0:
            work.append([i,rev,-1,(start-cap_ns)*1e-6,None]);continue
        frame,t,ident,p,v,n,*_=frames[idx]
        dt=T-(t+m['row']*(p[1]-m['center']))
        base=np.array(p);vel=np.array(v)
        visual=base+vel*dt
        vr=visual
        if m['row']:
            dx=(T-t)/(1-vel[1]*m['row'])
            vr=base+vel*dx
        ops=[(base,base),(visual,vr),None]
        # Send each simple control as soon as it is computed; rotate order of dispatch.
        for arm in (np.roll([0,1,2],(i+rev)%3) if only is None else (only,)):
            arm=int(arm)
            ans=gyro.warp(base,t,T) if arm==2 else ops[arm]
            wz=float(yaw(ans[0],m['K'],m['D'])[0])
            sc.send_bytes(WIRE.pack(chunk,i,arm,rev,ident,frame,T,due,*ans[0],*ans[1],0.,0.,wz))
        work.append([i,rev,frame,(start-cap_ns)*1e-6,(time.monotonic_ns()-start)*1e-6,1000*(T-gyro.time[gyro.last]) if only is None or only==2 else None])
    sc.send_bytes(b'');assert sc.recv_bytes()==b'CLOSED'
    sp.join();thread.join();fp.join()
    assert sp.exitcode==fp.exitcode==0
    write(folder/'frontend.json',dict(tag=tag,mode=mode,j=j,t0=t0,ticks=ticks.tolist(),frames=frames,
                                        skipped=skip,work=work,wire_bytes=WIRE.size))
    print(g,len(ticks),len(frames),flush=True)

if __name__=='__main__':
    for lane,mode in enumerate(['actual','replay50','norm30']):
        for b,j in enumerate([750,2350,3950,5550,7150,8750]):
            run('go',mode,j,6*lane+b)
    for k,tag in enumerate(SPEC['holdout']):
        for b,j in enumerate([145,445]):
            run(tag,'jpeg10',j,18+k*2+b)
