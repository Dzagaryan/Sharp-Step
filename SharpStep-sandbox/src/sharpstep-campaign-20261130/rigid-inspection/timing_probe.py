"""Diagnostic replica with absolute process timestamps of the rendered frame through the native joint write."""
from native import *
class Probe(Opt):
    def __init__(self,*args):
        super().__init__(*args);self.host_centers={};self.host_images={};self.host_writes=[]
    def sample(self,t,*values):
        i=self.sub
        if i<18 and t+1e-10>=(i+.5)/10 and i not in self.host_centers:self.host_centers[i]=time.perf_counter_ns()
        start=time.perf_counter_ns();super().sample(t,*values)
        if self.sub>i:self.host_images[i]=(start,time.perf_counter_ns())
    def steer(self,*args):
        self.decision_start=time.perf_counter_ns();u=super().steer(*args);self.decision_end=time.perf_counter_ns();return u
    def applied(self,t,yaw,action):
        if self.issued_m is None or not hasattr(self,'rec'):return
        t0,b,target=self.issued_m;assert abs(t0-t)<1e-10 and target.shape==(12,) and action.shape==(12,)
        assert abs(b[1]-self.rec['vy'])<1e-6 and abs(yaw-self.rec['u'])<1e-6
        raw=np.ascontiguousarray(target,'<f4').tobytes();self.seq+=1;packet=HDR.pack(self.seq,t,yaw)+raw;now=time.perf_counter_ns()
        assert os.write(self.req,packet)==len(packet);seq,receipt=ACK.unpack(os.read(self.resp,ACK.size));acked=time.perf_counter_ns();assert seq==self.seq
        self.writes.append(dict(seq=seq,apply=t,hash=hashlib.sha256(raw).hexdigest(),actor=hashlib.sha256(np.ascontiguousarray(action).tobytes()).hexdigest(),
                                ipc_ms=(receipt-now)*1e-6,**self.rec))
        idx=self.rec['frame'];self.host_writes.append(dict(seq=seq,frame=idx,sim_apply=t,center_host=self.host_centers.get(idx),
            image_closed_host=self.host_images.get(idx),decision_start=self.decision_start,decision_end=self.decision_end,copy_send=now,copy_recv=receipt,ack_received=acked))
    def save(self,status):
        super().save(status);write(self.out/'wall.json',dict(centers=self.host_centers,images=self.host_images,writes=self.host_writes))
if __name__=='__main__':
    mode=sys.argv[1];key='bodycam-dev-01-left';path=D/'clock'/mode;path.mkdir(exist_ok=True,parents=True)
    spec=read(D/'dev/design.json');c=next(v for v in spec['clips'] if v['clip_id']==key);obj=Probe(path/'vision',c,mode)
    a=argparse.Namespace(mode=mode,clip=key,design=D/'dev/design.json',arm='fixed20-photon',output=path,assets=ROOT/'assets/go2-rough')
    try:
        with patch.object(photon_servo,'PhotonServo',lambda *unused,**kw:obj),patch.object(native_servo,'collect',hooked()):
            native_servo.run(a)
    except BaseException:traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
