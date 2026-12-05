"""Actual RAW12 publisher, causal image worker, 50-Hz actor and independent joint receiver."""
from pathlib import Path
import argparse,ctypes,hashlib,json,multiprocessing as mp,os,struct,sys,time,zlib,threading
from collections import deque
import cv2,numpy as np,torch
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'confirm';BASE=HERE.parents[1];ROOT=HERE.parents[3]
sys.path[:0]=[str(HERE.parent/'runtime'),str(BASE/'timely-point'),str(BASE/'deadline-optics')]
from camera import Camera,unpack,mhc,to8
from raw_camera.runtime import RawCamera
from tracker import Tracker
from replay import actor
NOW=time.monotonic_ns
W,H=384,216;RSH=(2,12,H,W,3)
CAM=struct.Struct('<IddIQ');CMD=struct.Struct('<iiiqI12f')
IDS=[f'{i:04d}' for i in range(1,46,4)]
def wait(stamp):
    now=NOW()
    if now<stamp:time.sleep((stamp-now)*1e-9)
def cpu(*cores):os.sched_setaffinity(0,set(cores))
def select(direct):
    gray=cv2.cvtColor(direct,cv2.COLOR_RGB2GRAY);mask=np.zeros_like(gray);mask[10:-10,10:-10]=255
    pts=cv2.goodFeaturesToTrack(gray,96,.02,6,mask=mask)
    if pts is None:return None
    pts=pts[:,0]
    return pts[np.argmin(np.linalg.norm(pts-[215.,103.],axis=1))]
def packed(q):
    v=q.astype('<u2',copy=False).reshape(-1,2);b=np.empty((len(v),3),'u1')
    b[:,0]=v[:,0]>>4;b[:,1]=v[:,1]>>4;b[:,2]=(v[:,0]&15)|((v[:,1]&15)<<4)
    return b.tobytes()
def publisher(jobs,status,frames):
    cpu(29);cache={}
    while True:
        work=jobs.recv()
        if work is None:return
        key,start,l,ms,adc=work
        if (key,start,l) not in cache:
            with np.load(SRC/'images'/key/f'{start}.npz') as ar:
                ts=ar['centers'];raw=[packed(q) for q in ar[f'raw_{l}']]
            with np.load(SRC/'motion'/(key+'.npz')) as s:
                t=s['time_s'];arr=s['imu_available_s'] if 'imu_available_s' in s else t
                w=s['imu'].reshape(-1,6)[:,:3]
                at=max(0,np.searchsorted(arr,ts[0]-.05,side='right')-1);blocks=[]
                for c in ts:
                    end=np.searchsorted(arr,c+ms/2000,side='right')
                    blocks.append(np.column_stack((t[at:end],arr[at:end],w[at:end])).astype('<f8').tobytes());at=end
            cache[key,start,l]=(ts,raw,blocks)
        ts,raw,blocks=cache[key,start,l];status.send(ts.tolist())
        epoch,origin=jobs.recv();out=[]
        for i,(center,b,imu) in enumerate(zip(ts,raw,blocks)):
            cap=epoch+round((center-origin)*1e9);due=cap+round((ms/2+adc)*1e6)
            wait(due);entered=NOW();payload=CAM.pack(i,center,center+ms/2000,len(imu),due)+imu+b
            frames.send_bytes(payload);sent=NOW()
            out.append(dict(id=i,center=cap,due=due,entered=entered,sent=sent,crc=zlib.crc32(b)))
        status.send(out)
def imaging(jobs,status,rawpipe,features,share):
    cpu(24,25,26,27,28,29);cv2.setNumThreads(1);torch.set_num_threads(2)
    buffers=np.frombuffer(share,dtype='u1').reshape(RSH)
    restored=Camera();base=RawCamera()
    sample=np.full((H,W),1500,'<u2').tobytes()
    for i in range(4):
        t=i/30
        for k in range(7):
            stamp=t+(k-6)*.004
            restored.push_imu(float(stamp),float(stamp),[.1,0.,.1])
        restored.process(sample,i,t,1000,8,lambda *unused:None)
        base.process(np.frombuffer(sample,'<u2').reshape(H,W),t,1000,8)
    status.send('started')
    while True:
        job=jobs.recv()
        if job is None:restored.close();return
        l,ms,mode=job;restored.reset();base.reset();records=[];trackers={};point=None
        status.send('ready')
        for i in range(12):
            p=rawpipe.recv_bytes();read=NOW()
            fid,center,cut,n_imu,release=CAM.unpack_from(p);assert fid==i
            imu=np.frombuffer(p,dtype='<f8',count=n_imu//8,offset=CAM.size).reshape(-1,5)
            b=memoryview(p)[CAM.size+n_imu:];assert len(b)==W*H*3//2
            if mode in ('full','dual'):
                for stamp,arrival,x,y,z in imu:
                    assert arrival<=cut
                    restored.push_imu(float(stamp),float(arrival),(x,y,z))
            raw8=None;init=None
            if mode in ('mhc','base') or i==0:raw8=unpack(b,'csi2',128,3968)
            if mode=='mhc' or i==0:init=to8(mhc(raw8))
            if i==0:
                point=select(init)
                if point is not None:
                    for j in (0,1):trackers[j]=Tracker(point,'recover_group')
            def deliver(frame,stage,rgb):
                if mode=='full' and stage=='base':return
                slot=int(stage=='candidate');done=NOW()
                ok,xy=trackers[slot].process(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)) if point is not None else (False,np.array([0.,0.]))
                buffers[slot,i]=rgb;crc=zlib.crc32(rgb);features.send((i,slot,bool(ok),xy.tolist(),crc));feature=NOW()
                records.append(dict(i=i,slot=slot,read=read,rgb=done,feature=feature,ok=bool(ok),xy=xy.tolist(),crc=crc,raw_crc=zlib.crc32(b)))
            if mode=='mhc':deliver(i,'base',init)
            elif mode=='base':deliver(i,'base',base.process(raw8,center,l,ms))
            else:restored.process(b,i,float(center),l,ms,deliver,fmt='csi2')
        status.send((None if point is None else point.tolist(),records))
def sink(jobs,status,commands):
    cpu(29)
    while True:
        n=jobs.recv()
        if n is None:return
        status.send('ready');rows=[]
        for _ in range(n):
            data=commands.recv_bytes();at=NOW();tick,fid,slot,wrote,crc,*joints=CMD.unpack(data)
            assert np.isfinite(joints).all()
            rows.append(dict(tick=tick,fid=fid,slot=slot,wrote=wrote,recv=at,crc=crc,joints=joints))
        status.send(rows)
def make(ctx,func,*args):
    listen,send=ctx.Pipe(False);rcv,response=ctx.Pipe(False)
    p=ctx.Process(target=func,args=(listen,response,*args),daemon=True);p.start()
    return send,rcv,p
class TimedReports:
    """Timestamp complete feature-packet reception independently of the 50-Hz actor thread."""
    def __init__(self,reader):
        self.items=deque();self.condition=threading.Condition();self.count=0;self.begin=0
        self.reader=reader
        threading.Thread(target=self._run,daemon=True).start()
    def _run(self):
        while True:
            try:record=self.reader.recv()
            except (OSError,EOFError):return
            with self.condition:
                self.items.append((NOW(),record));self.count+=1;self.condition.notify_all()
    def at(self,cut):
        records=[]
        with self.condition:
            while self.items and self.items[0][0]<=cut:records.append(self.items.popleft())
        return records
    def finish(self,expected):
        with self.condition:
            if not self.condition.wait_for(lambda:self.count>=self.begin+expected,timeout=5):raise RuntimeError('missing feature report')
            assert self.count==self.begin+expected
            self.items.clear();self.begin=self.count

def single(tubes,actor_,rgb,key,start,l,ms,adc,mode):
    p,v,s,features,commands=tubes;p[0].send((key,start,l,ms,adc));v[0].send((l,ms,mode));ts=np.array(p[1].recv())
    begin=np.floor(ts[0]*50)/50-.020
    ticks=begin+np.arange(int(np.ceil((ts[-1]-begin+.18)*50))+1)/50
    with np.load(HERE/'actors'/(key+'.npz')) as a:
        ticks=ticks[ticks<=a['time'][-1]+1e-8];ix=np.searchsorted(a['time'],ticks-1e-6);assert np.max(abs(a['time'][ix]-ticks))<1e-5
        obs,original=a['obs'][ix],a['actions'][ix];order,scale,offset=a['order'],a['scale'],a['offset']
    s[0].send(len(ticks));assert v[1].recv()==s[1].recv()=='ready'
    epoch=NOW()+25_000_000;p[0].send((epoch,begin))
    used=(-1,-1);crc=0;yaw=None;previous=None;verify=[];nominal=[];angles_delta=[];last_rx=None;input_times=[]
    with torch.inference_mode():
        for j,t in enumerate(ticks):
            anchor=epoch+round((t-begin)*1e9);wait(anchor);nominal.append(anchor)
            for rx,packet in features.at(anchor):
                fid,slot,ok,xy,check=packet
                if ok and (fid,slot)>=used:
                    used=(fid,slot);crc=check;last_rx=rx;yaw=float(np.clip(-2.4*(xy[0]-191.5)/276.,-.7,.7))
            input_times.append(last_rx)
            x=obs[j].copy()
            if yaw is not None:x[11]=yaw
            if previous is not None:x[36:48]=previous
            a=actor_(torch.from_numpy(x)[None])[0].numpy()
            if j==0:np.testing.assert_allclose(a,original[j],atol=2e-5,rtol=0.)
            previous=a;joints=np.asarray((a*scale+offset)[order],dtype='<f4')
            wrote=NOW();commands.send_bytes(CMD.pack(j,*used,wrote,crc,*joints))
            verify.append(hashlib.sha256(joints.tobytes()).hexdigest());angles_delta.append(float(np.sqrt(np.mean(((a-original[j])*scale)**2))))
    stamps=p[1].recv();point,logs=v[1].recv();motor=s[1].recv()
    features.finish(24 if mode=='dual' else 12)
    for j,r in enumerate(motor):
        assert r['tick']==j and hashlib.sha256(np.array(r['joints'],dtype='<f4').tobytes()).hexdigest()==verify[j]
        r['nominal']=nominal[j];r['delta_native_rms_rad']=angles_delta[j];r['feature_recv']=input_times[j]
        assert r['feature_recv'] is None or r['feature_recv']<=r['nominal']
    for r in logs:assert stamps[r['i']]['crc']==r['raw_crc'] and zlib.crc32(rgb[r['slot'],r['i']])==r['crc']
    for r in motor:
        if r['fid']>=0:assert zlib.crc32(rgb[r['slot'],r['fid']])==r['crc']
    return dict(job=[key,start,l,ms,adc,mode],point=point,stamps=stamps,logs=logs,motor=motor)
def main():
    cpu(24,25,26,27,28,29);ctx=mp.get_context('spawn')
    share=ctx.RawArray(ctypes.c_uint8,int(np.prod(RSH)));rgb=np.frombuffer(share,'u1').reshape(RSH)
    frames,rawsend=ctx.Pipe(False);features,fsend=ctx.Pipe(False);cmds,csend=ctx.Pipe(False)
    p=make(ctx,publisher,rawsend);v=make(ctx,imaging,frames,fsend,share);s=make(ctx,sink,cmds);cpu(28);torch.set_num_threads(1);cv2.setNumThreads(1)
    model=actor();from scoring import score
    features=TimedReports(features)
    assert v[1].recv()=='started'
    jobs=[]
    for key in IDS:
        periods=json.loads((SRC/'images'/key/'complete.json').read_text())['windows']
        for start in periods:
            for l,ms in [(50,20),(1000,8)]:
                for adc in (2,14):
                    for mode in ('mhc','base','full','dual'):jobs.append((key,start,l,ms,adc,mode))
    np.random.default_rng(7639281).shuffle(jobs)
    try:
        for j,job in enumerate(jobs):
            k,st,l,ms,adc,m=job;dest=HERE/'strict'/k/f'{st}-{l}-{adc}-{m}.json'
            if dest.exists():continue
            rec=single((p,v,s,features,csend),model,rgb,*job);rec['frames']=score(rec,rgb);dest.parent.mkdir(exist_ok=True,parents=True)
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(rec,allow_nan=False));tmp.replace(dest)
            print(j+1,len(jobs),job,flush=True)
    finally:
        for a,b,proc in (p,v,s):a.send(None)
        for a,b,proc in (p,v,s):proc.join(4)
if __name__=='__main__':main()
