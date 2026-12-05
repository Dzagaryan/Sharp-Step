"""Finite equal detection-grid controls and visually selected ROI with partial native ISP."""
from pathlib import Path
import cv2,numpy as np,sys,multiprocessing as mp,secrets,time,os,json
HERE=Path(__file__).resolve().parent
from host import ev,consume,pack,now,PER,read,write,DenseImage,Read
from camera import boxes,u8
MODES=['ordinary-1.5-9','ordinary-2-9','ordinary-3-9','ordinary-1.5-5','ordinary-1.5-7',
    'bin-2-9','bin-3-9','low-2-9','low-3-9','high-1-9','high-1.5-9','roiHigh-1-9','roiLow-2-9']


class Reader(Read):
    def __init__(self,source,scale,win):
        super().__init__(('high' if source in ('high','roiHigh') else 'low')+'-full-'+scale)
        params=self.quick.det.getDetectorParameters();params.adaptiveThreshWinSizeMin=int(win);params.adaptiveThreshWinSizeMax=int(win)
        self.quick.det.setDetectorParameters(params)
        self.patches=None;self.high_patch=False
    def direct(self,gray,dx,dy):
        if self.patches is None:return super().direct(gray,dx,dy)
        found=[]
        for img,x,y in self.patches:
            found+=super().direct(img,x,y)
        return found


def spatial(raw,dose):
    rgb=cv2.cvtColor(raw,cv2.COLOR_BayerRGGB2RGB)
    x=(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f4')-128)*(255./3840)
    mean=cv2.blur(x,(5,5));v=cv2.blur(x*x,(5,5))-mean*mean
    scale=255/dose;noise=.28*(np.maximum(0,mean)*scale+9*scale**2)
    return u8(mean+np.maximum(0,1-noise/np.maximum(v,.0001))*(x-mean))

def run():
    os.sched_setaffinity(0,{10});cv2.setNumThreads(1)
    ctx=mp.get_context('spawn');sid=secrets.token_hex(8);key=secrets.token_bytes(32)
    folder=HERE/'receipts/scale';folder.mkdir(parents=True,exist_ok=True)
    inbox,tx=ctx.Pipe(duplex=False);rx,outbox=ctx.Pipe(duplex=False)
    worker=ctx.Process(target=consume,args=(inbox,outbox,key,sid,folder/(sid+'.jsonl')));worker.start()
    inbox.close();outbox.close();assert rx.recv_bytes(32)==b'ready';rows=[]
    for i,d in enumerate(sorted((HERE/'captures/dev').glob('*'))):
        with np.load(d/'raw.npz') as z:clock=z['centers'];dense={l:z['equal'+str(l)] for l,ms in ev.LEVELS}
        with np.load(HERE.parent/'captures/dev'/d.name/'obs.npz') as z:ordinary={l:z['raw'+str(l)] for l,ms in ev.LEVELS}
        for li,(l,ms) in enumerate(ev.LEVELS):
            order=(i*5+li*3)%len(MODES)
            for label in MODES[order:]+MODES[:order]:
                source,scale,win=label.split('-');det=Reader(source,scale,win);roi=source.startswith('roi')
                is_ord=source=='ordinary';frames=ordinary[l] if is_ord else dense[l];dose=l*ms/32
                cam=ev.Front('prehead') if is_ord else DenseImage();start=now()+8_000_000;events=[]
                for j,(raw,t) in enumerate(zip(frames,clock)):
                    plan=start+int(j*PER);delay=plan-now()
                    if delay>0:time.sleep(delay/1e9)
                    arrival=now()
                    if is_ord:
                        low=cv2.cvtColor(cam.process(raw,t,l,ms),cv2.COLOR_RGB2GRAY);high=low
                    else:high,low=cam.step(raw,dose,source=='bin' or roi)
                    areas=boxes(low,j) if roi else [(0,0,384,216)]
                    if roi:
                        patches=[];native=source=='roiHigh'
                        for x,y,x2,y2 in areas:
                            guide=low[y:y2,x:x2]
                            if native:
                                img=spatial(raw[2*y:2*y2,2*x:2*x2],dose)
                                base=cv2.resize(img,(guide.shape[1],guide.shape[0]),interpolation=cv2.INTER_AREA)
                                diff=guide.astype('f4')-base
                                signal=u8(img.astype('f4')+cv2.resize(diff,(img.shape[1],img.shape[0]),interpolation=cv2.INTER_LINEAR))
                                patches.append((signal,2*x,2*y))
                            else:patches.append((guide,x,y))
                        det.patches=patches
                        if native:
                            # Read.step needs only full shape for mapping; pixel access is exclusively in selected crops.
                            high=np.broadcast_to(np.uint8(0),(432,768))
                    prepared=now();objects=det.step(high,low);detected=now();end=plan+int(PER)
                    packet=pack(dict(session=sid,stream=f'{d.name}/{l}/{label}',frame=j,scheduled=plan,deadline=end,detections=objects),key)
                    tx.send_bytes(packet);ack=json.loads(rx.recv_bytes(65536))
                    events.append(dict(slot=j,scheduled=plan,arrival=arrival,prepared=prepared,detected=detected,ack=ack,
                        timely=ack['status']=='applied' and ack['committed_ns']<=end,outputs=objects,tiles=areas,
                        raw_bytes=raw.nbytes,report_bytes=len(packet)))
                rows.append(dict(clip=d.name,light=l,mode=label,events=events))
        print('signed scale',d.name,flush=True)
    tx.close();worker.join(timeout=10);rx.close();assert worker.exitcode==0
    write(folder/(sid+'-events.json'),dict(session=sid,records=rows));write(HERE/'scale-session.json',dict(session=sid))
if __name__=='__main__':run()
