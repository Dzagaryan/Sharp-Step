"""Replayed local Bayer reads with distinct source clock and real byte delivery."""
from experiment_burst import *
import struct,hashlib,multiprocessing as mp
HEAD=struct.Struct('<IIIIQdd');BYTES=192*108*2;WARM=[]
def mosaic(img):
    s=img[:,:,1].copy();s[0::2,0::2]=img[0::2,0::2,0];s[1::2,1::2]=img[1::2,1::2,2];return s
def adc(im,dose,rng):
    a=rng.poisson(mosaic(im)*dose)+rng.normal(0,3.8,(H,W))
    return np.rint(a+64).clip(0,4095).astype('<u2')
def decode(raw,dose):
    # Explicit RGGB pattern at (0,0), return linear RGB after bilinear interpolation.
    return (cv2.demosaicing(raw,cv2.COLOR_BayerRGGB2RGB).astype(np.float32)-64)/dose
def acquire():
    data=[]
    for k,(sp,peers) in enumerate(cases(HOLD)):
        if k//3 not in (0,1,2,18,19,20):continue
        c=Case(HOLD,sp,peers);p,r=c.native(np.array(c.centers[0]-5/30));stage=Stage(p,r,sp['scene_seed'])
        imgs,ref,uv=stage.observation(c,None,None,c.centers,.020);bs=stage.observation(c,None,None,(c.centers[:,None]+(np.arange(4)-1.5)*.005).ravel(),.005)[0].reshape(4,4,H,W,3)
        for i,center in enumerate(c.centers):
            rng=np.random.default_rng(np.random.SeedSequence([sp['scene_seed'],i,73871]))
            m=(c.data['time_s']>=center-.035)&(c.data['time_s']<=center+.010+1e-12)
            data.append(dict(family=sp['family'],clip=sp['clip_id'],frame=i,c=center,a=adc(imgs[i],200,rng),b=[adc(b,50,rng) for b in bs[i]],gyro=c.data['imu'][m,:3],t=c.data['time_s'][m],ref=ref[i],coord=uv[i]))
    assert len(data)==72;return data
def writeall(fd,v):
    a=memoryview(v)
    while len(a):a=a[os.write(fd,a):]
def readn(fd,n):
    b=bytearray()
    while len(b)<n:
        p=os.read(fd,n-len(b));assert p;b.extend(p)
    return bytes(b)
def source(data,method,fd,ctl,cpu):
    os.sched_setaffinity(0,{cpu});epoch=time.perf_counter_ns()+20_000_000;ctl.send(epoch)
    for k,d in enumerate(data):
        arr=d['b'] if method!='single' else [d['a']]
        for j,a in enumerate(arr):
            close=(k/30+.020 if method=='single' else k/30+(j+1)*.005)
            deadline=epoch+round((close+.003125)*1e9)
            pause=(deadline-time.perf_counter_ns())*1e-9
            if pause>0:time.sleep(pause)
            t=time.perf_counter_ns()
            payload=HEAD.pack(k,j,len(arr),a.nbytes,t,d['c'],close)+a.tobytes()
            writeall(fd,payload)
    os.close(fd);ctl.close()
def simulate(data,method):
    reader,writer=os.pipe();pa,ch=mp.get_context('fork').Pipe();pr=mp.get_context('fork').Process(target=source,args=(data,method,writer,ch,int(os.environ.get("BURST_CPU","24"))+1))
    pr.start();os.close(writer);ch.close();epoch=pa.recv();rows=[]
    for k,d in enumerate(data):
        arr=[];amount=0;emit=0;arrival=0;cpu=0
        for j in range(1 if method=='single' else 4):
            hdr=readn(reader,HEAD.size);idx,idx2,n,numbytes,emit,center,close=HEAD.unpack(hdr)
            assert idx==k and idx2==j and center==d['c'] and numbytes==BYTES
            raw=readn(reader,numbytes);arrival=time.perf_counter_ns();amount+=numbytes+HEAD.size
            tic=time.process_time_ns();a=np.frombuffer(raw,'<u2').reshape(H,W)
            assert raw==(d['a'] if method=='single' else d['b'][j]).tobytes()
            arr.append(decode(a,200 if method=='single' else 50));cpu+=time.process_time_ns()-tic
        begin=time.process_time_ns()
        img=arr[0] if method=='single' else fusion(method,arr,d['t'],d['gyro'],d['c'],None)[0]
        img=finish(img,'g06',200);now=time.perf_counter_ns();cpu+=time.process_time_ns()-begin
        age=(now-(epoch+round((k/30+.020)*1e9)))*1e-6
        xy=np.rint(d['coord']).astype(int);valid=(xy[:,:,0]>=0)&(xy[:,:,0]<W)&(xy[:,:,1]>=0)&(xy[:,:,1]<H)
        ix=xy[:,:,0][valid];iy=xy[:,:,1][valid]
        rows.append(dict(family=d['family'],clip=d['clip'],frame=d['frame'],label=method,full=psnr(img,d['ref']),
            target=psnr(img[iy,ix],d['ref'][iy,ix]) if len(ix) else None,coverage=float(valid.mean()),cpu_ms=cpu*1e-6,
            close_to_rgb_ms=age,last_arrival_to_rgb_ms=(now-arrival)*1e-6,final_wire_ms=(arrival-emit)*1e-6,bytes=amount,n_reads=len(arr),by_next=int(age<=1000/30-20)))
    pr.join();assert pr.exitcode==0;os.close(reader);pa.close();return rows
if __name__=='__main__':
    os.sched_setaffinity(0,{int(os.environ.get("BURST_CPU","24"))});cv2.setNumThreads(1)
    data=acquire();out=[]
    for method in ('single','imu','fast'):out+=simulate(data,method)
    savecsv(HERE/'bayer-transport.csv',out)
    rows=[]
    for m in ['single','imu','fast']:
        r=[v for v in out if v['label']==m];rows.append(dict(method=m,n=len(r),full=np.mean([v['full'] for v in r]),target=np.nanmean(np.array([v['target'] for v in r],float)),bytes=r[0]['bytes'],
        by_next=sum(v['by_next'] for v in r),**{a+'_p95':np.percentile([v[a] for v in r],95) for a in ('cpu_ms','close_to_rgb_ms','last_arrival_to_rgb_ms','final_wire_ms')}))
    savecsv(HERE/'bayer-summary.csv',rows)
