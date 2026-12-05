"""One real published actor execution. Local byte copy is audited against every actual 12D write."""
import argparse,sys,os,time,json,hashlib,struct,inspect,importlib.util,traceback,multiprocessing as mp
from collections import deque
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
D=Path(__file__).resolve().parent;ROOT=D.parents[2]
sys.path.insert(0,str(ROOT/'control_gs'))
import native_servo,photon_servo,motions_isaac
# Keep the original module named render for the ordinary camera dependency.
import render as original_render
sys.path.insert(0,str(D.parent/'target-mount'))
sp=importlib.util.spec_from_file_location('finite_rgb_scene',D.parent/'target-mount/render.py')
scene=importlib.util.module_from_spec(sp);sp.loader.exec_module(scene)
sp=importlib.util.spec_from_file_location('printed_template',D.parent/'target-mount/tracked-vision/tracker.py')
tracker=importlib.util.module_from_spec(sp);sp.loader.exec_module(tracker)
sys.path.insert(0,str(D))
from setup import read,write
from policy import Policy,goalrate
HDR=struct.Struct('<Idd');ACK=struct.Struct('<IQ')
def sink(rd,wr):
    while True:
        row=os.read(rd,512)
        if row==b'END':break
        stamp=time.perf_counter_ns();assert len(row)==HDR.size+48
        seq,t,u=HDR.unpack_from(row);v=np.frombuffer(row,dtype='<f4',count=12,offset=HDR.size);assert np.isfinite(v).all()
        os.write(wr,ACK.pack(seq,stamp))
class Opt:
    def __init__(self,out,case,mode):
        self.out=out;out.mkdir(parents=True,exist_ok=True);self.case=case;self.mode=mode;self.pk=case['packet']
        self.policy=Policy(mode,read(D/'system.json'),case['depth']);self.cam=None;self.clocks=[];self.gyro=[];self.positions=[];self.rot=[];self.history=[];self.images=[];self.detections=[];self.sub=0
        self.last=0;self.issued_m=None;self.observer=None;self.motor=None;self.w=[];self.writes=[];self.seq=0
        self.pairs=[os.pipe2(os.O_NONBLOCK|os.O_CLOEXEC) for _ in range(2)]
        rd,self.req=os.pipe();self.resp,wr=os.pipe();self.child=mp.get_context('fork').Process(target=sink,args=(rd,wr));self.child.start();os.close(rd);os.close(wr)
        self.wire=[]
    def telemetry(self,t,gyro,*_):self.clocks.append(t);self.gyro.append(np.asarray(gyro,dtype=float).copy())
    def stance(self,*args):pass
    def events(self,t):
        if not self.wire and t>=self.pk['issue']-1e-10:
            b=json.dumps(self.pk,sort_keys=True,separators=(',',':')).encode('ascii')
            self.wire.append(dict(kind='issued',t=t,hex=b.hex()))
            for _,w in self.pairs:assert os.write(w,b)==len(b)
        if self.observer is None and self.wire and t>self.wire[0]['t']+1e-10:
            b=os.read(self.pairs[1][0],512);self.observer=json.loads(b);self.wire.append(dict(kind='observer',t=t,hex=b.hex()))
    def lateral(self,t,nominal):
        if self.motor is None and self.wire:
            b=os.read(self.pairs[0][0],512);self.motor=json.loads(b);self.wire.append(dict(kind='motor',t=t,hex=b.hex()))
        assert abs(nominal)<1e-7
        self.last=goalrate(self.motor,t);return self.last
    def sample(self,t,p,quat,gyro):
        self.events(t);self.positions.append(np.array(p));self.rot.append(np.array(quat))
        if self.cam is None:
            R=Rotation.from_quat(np.asarray(quat)[[1,2,3,0]]).as_matrix();self.cam=scene.Stage(np.asarray(p),R,self.case['scene_seed'])
            d=self.case['depth'];M=self.cam.params[1];M[:,:2]*=d;M[:,2]=p+d*(M[:,2]-p)-d*np.tan(self.case['bearing'])*R[:,1]
            self.target=M@np.array([37.5,27.5,1.]);self.templ=np.ascontiguousarray(self.cam.textures[1][20:36,30:46]);self.origin=np.asarray(p);self.origin_rot=R
        center=(self.sub+.5)/10
        if t<center+.01-1e-10 or self.sub>=18:return
        ts=np.array(self.clocks[-12:]);pos=np.array(self.positions[-12:]);q=np.array(self.rot[-12:])
        at=center+(np.arange(48)+.5-24)*.020/48;assert at[0]>=ts[0]-1e-10 and at[-1]<=t+1e-10
        ps=np.column_stack([np.interp(at,ts,v) for v in pos.T]);rs=Slerp(ts,Rotation.from_quat(q[:,[1,2,3,0]]))(at).as_matrix()
        avg=np.zeros((108,192,3),float)
        for pp,rr in zip(ps,rs):avg+=self.cam.draw(pp,rr)
        rng=np.random.default_rng(np.random.SeedSequence([self.case['scene_seed'],self.sub,674]))
        photo=((np.rint(rng.poisson(200*avg/48)+rng.normal(0,3,size=avg.shape)+64).clip(0,4095)-64)/200).astype('f4')
        ok,xy,s1,s2,ms=tracker.localize(photo,self.templ);ready=center+.010+.030+ms*.001
        if ok:self.history.append((ready,center,xy,self.sub))
        self.images.append(np.rint(photo.clip(0,1)*255).astype('u1'));self.detections.append(dict(id=self.sub,center=center,ready=ready,ok=bool(ok),xy=xy.tolist(),search_ms=ms));self.sub+=1
    def steer(self,t,base):
        packet=self.observer
        if self.mode=='wrong' and packet:packet=dict(packet,vy=-packet['vy'])
        if self.mode=='late':packet=None
        ts=np.array(self.clocks);g=np.array(self.gyro)
        assert not len(ts) or ts[-1]<=t+1e-9
        begin=time.perf_counter_ns();u,rec=self.policy.use(t,self.history,ts,g,self.last,packet);cost=(time.perf_counter_ns()-begin)*1e-6
        self.rec=dict(t=t,u=u,vy=self.last,policy_ms=cost,**rec);return u
    def issued(self,t,body,joints):self.issued_m=(t,np.array(body),np.array(joints))
    def applied(self,t,yaw,action):
        if self.issued_m is None or not hasattr(self,'rec'):return
        t0,b,target=self.issued_m;assert abs(t0-t)<1e-10 and target.shape==(12,) and action.shape==(12,)
        assert abs(b[1]-self.rec['vy'])<1e-6 and abs(yaw-self.rec['u'])<1e-6
        raw=np.ascontiguousarray(target,'<f4').tobytes();self.seq+=1;packet=HDR.pack(self.seq,t,yaw)+raw;now=time.perf_counter_ns()
        assert os.write(self.req,packet)==len(packet);seq,receipt=ACK.unpack(os.read(self.resp,ACK.size));assert seq==self.seq
        self.writes.append(dict(seq=seq,apply=t,hash=hashlib.sha256(raw).hexdigest(),actor=hashlib.sha256(np.ascontiguousarray(action).tobytes()).hexdigest(),
                                ipc_ms=(receipt-now)*1e-6,**self.rec))
    def save(self,status):
        os.write(self.req,b'END');self.child.join();assert self.child.exitcode==0
        if self.cam is not None:
            np.savez_compressed(self.out/'observations.npz',rgb=np.array(self.images),clocks=self.clocks,gyro=self.gyro,
                                position=self.positions,orientation=self.rot,world_target=self.target,origin=self.origin,origin_rot=self.origin_rot)
        write(self.out/'audit.json',dict(status=status,writes=self.writes,wire=self.wire,images=self.detections))
    def finish(self):self.save('complete')
def hooked():
    # Deliberately use the stock actuator/physics path. The current callback gains just one input,
    # decoded from a real motor-side byte packet, next to the stock visual-yaw command.
    src=inspect.getsource(motions_isaac.collect);needle='value[2] = float(vision.steer(max(0., relative_s), float(value[2])))'
    assert src.count(needle)==1
    src=src.replace(needle,'value[1] = float(vision.lateral(max(0., relative_s), float(value[1])))\n                '+needle)
    env=dict(vars(motions_isaac));exec(compile(src,'<scheduled-lateral-adapter>','exec'),env);return env['collect']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True);p.add_argument('--clip',required=True);p.add_argument('--design',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--assets',type=Path,default=ROOT/'assets/go2-rough');p.add_argument('--arm',default='fixed20-photon');a=p.parse_args()
    clip=next(v for v in read(a.design)['clips'] if v['clip_id']==a.clip);obj=Opt(a.output/'vision',clip,a.mode)
    try:
        with patch.object(photon_servo,'PhotonServo',lambda *unused,**kw:obj),patch.object(native_servo,'collect',hooked()):
            native_servo.run(a)
    except BaseException as e:
        if 'Unexpected reset at simulator step' in str(e):
            obj.save(str(e));sys.stdout.flush();sys.stderr.flush();os._exit(0)
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
