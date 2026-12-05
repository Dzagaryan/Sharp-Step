"""Conditional output contract. A physical-frame byte producer and pose sink both run locally."""
import json,sys,cv2,numpy as np,time,struct,socket,os,zlib
import multiprocessing as mp
from scipy.spatial.transform import Rotation
from design_codec import HERE,BASE,data,ride_info,nearest,geo,write
from frontend import GrayPose
from packet_source import mono,tcpu,wait_until
from y_plane import YProjector
from replay_live import receiver
from parallel_live import ParallelPose
HDR=struct.Struct('<4sBBIId');SIZE=384*216
class SplitGray(ParallelPose):
    def push(self,a,b):
        self.i+=1;i=self.i;self.sender.put((a,b));self.main.push(i,a,b)
        if i<36:return
        q=self.main.whole()
        if q is not None:return q,'raw'
        values,_,_=self.retrieve()
        return (Rotation.from_rotvec(values[1]),'raw-chain') if values[1] is not None else (None,'fail')

def prepare(row):
    d,_,cal,rig,crop=ride_info('holdout');ids=np.array(row['ids']);rr=nearest(d['right_t'],d['left_t'][ids[[0,12,24]]])
    observed=[];check=json.loads((HERE/'roi/new'/f"{row['b']}-{row['i']}.json").read_text());begin=tcpu()
    for side,(name,ii) in enumerate(zip(('left','right'),(ids,rr))):
        proj=YProjector(cal,crop,side);frames=[]
        cap=cv2.VideoCapture(str(data.CACHE/'long'/f'img_{name}.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        assert cap.set(cv2.CAP_PROP_CONVERT_RGB,0) and cap.set(cv2.CAP_PROP_POS_FRAMES,int(ii[0]))
        for j in range(int(ii[0]),int(ii[-1])+1):
            assert cap.grab()
            if j in ii:
                ok,img=cap.retrieve();assert ok;gray=proj(img)
                assert zlib.crc32(gray)==check[name][str(j)]
                frames.append((side,len(frames)*(12 if side else 1),j,float(d[name+'_t'][j]),gray))
        cap.release();observed+=frames
    return sorted(observed,key=lambda e:e[3]),rig,geo.integral(d,*d['left_t'][ids[[0,-1]]],cal['axes'][0]),(tcpu()-begin)*1e-6
def send_image(sock,events,ctl):
    ctl.send('ready');epoch,origin=ctl.recv();ct=time.process_time_ns();payload=0;ids=[]
    for side,i,j,ts,img in events:
        wait_until(epoch+round((ts-origin)*1e9));head=HDR.pack(b'YGO2',side,i,j,SIZE,ts)
        n=sock.sendmsg((head,memoryview(img)));assert n==HDR.size+SIZE;payload+=n;ids.append(j)
    ctl.send((payload,ids,(time.process_time_ns()-ct)*1e-6));sock.close();ctl.close()

def run(row,mode,obs,rig,ref,sink):
    ctx=mp.get_context('fork');read,send=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    control,child=ctx.Pipe()
    selected=[ev for ev in obs if ev[0]==0 or mode!='raw' or ev[1]==0]
    src=ctx.Process(target=send_image,args=(send,selected,child));src.start();send.close();child.close();assert control.recv()=='ready'
    split=mode=='light-2';front=SplitGray('light-2',rig) if split else GrayPose(mode,rig)
    origin=selected[0][3];epoch=mono()+25_000_000;ct=time.process_time_ns();control.send((epoch,origin))
    buffers={};order=0;frames=[];right_set={0} if mode=='raw' else {0,12,24};last=None
    for expected in selected:
        blob=read.recv(SIZE+HDR.size);magic,side,i,j,n,ts=HDR.unpack_from(blob)
        assert magic==b'YGO2' and len(blob)==SIZE+HDR.size and n==SIZE
        assert (side,i,j,ts)==expected[0:4];a=np.frombuffer(blob,'u1',offset=HDR.size).reshape(216,384)
        buffers[side,i]=(a,ts)
        while (0,order) in buffers and (order not in right_set or (1,order) in buffers):
            a,tl=buffers.pop((0,order));b,tr=buffers.pop((1,order),(None,tl))
            stamp=epoch+round((max(tl,tr)-origin)*1e9);start=mono()
            last=front.push(a,b)
            frames.append(dict(source_ms=(start-stamp)*1e-6,done_ms=(mono()-stamp)*1e-6));order+=1
    assert order==37 and not buffers
    q,path=last;rot=None if q is None else q.as_rotvec().tolist()
    sink.send((row['j'],path,rot));idx,receipt=sink.recv();assert idx==row['j']
    wire,ids,sourcecpu=control.recv();assert ids==[r[2] for r in selected]
    src.join();control.close();read.close()
    extra=0.
    if split:_,extra=front.finish()
    cpu=(time.process_time_ns()-ct)*1e-6+sourcecpu+extra;done=mono()
    theta=np.degrees(ref.magnitude());err=theta if q is None else np.degrees((ref.inv()*q).magnitude())
    inv=theta if q is None else np.degrees((q*ref).magnitude())
    return dict(b=row['b'],i=row['i'],j=row['j'],mode=mode,path=path,pose=rot,err=err,angle=theta,inverse=inv,
        useful=bool(q is not None and err<=2 and err<theta and (theta<1 or err<inv)),receipt=(receipt-stamp)*1e-6,
        drain=(done-stamp)*1e-6,all_cpu_ms=cpu,window_cpu_ms=cpu,physical_window_ms=1000*(selected[-1][3]-origin),
        producer_cpu_ms=sourcecpu,extra_cpu_ms=extra,wire_bytes=wire,payload_bytes=SIZE*len(selected),received_ids=ids,frames=frames)
def main(lane,lanes):
    cv2.setNumThreads(1);rows=json.loads((HERE/'design.json').read_text())['new'];modes=['raw','post-ready','light','demand','light-2']
    cx,rx=mp.Pipe();sink=mp.get_context('fork').Process(target=receiver,args=(rx,));sink.start();rx.close()
    try:
        for k,row in enumerate(rows):
            if k%lanes!=lane:continue
            dst=HERE/'results/wire'/f"{row['b']}-{row['i']}"
            if all((dst/(m+'.json')).exists() for m in modes):continue
            start=mono();obs,rig,ref,prep=prepare(row);prepwall=(mono()-start)*1e-6
            for m in modes[k%5:]+modes[:k%5]:
                target=dst/(m+'.json')
                if target.exists():continue
                rec=run(row,m,obs,rig,ref,cx);rec.update(offline_materialization_cpu_ms=prep,offline_materialization_wall_ms=prepwall);write(target,rec)
            print(row['b'],row['i'],flush=True)
    finally:cx.send(None);sink.join()
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
