from pathlib import Path
import cv2,numpy as np,sys,multiprocessing as mp,secrets,time,os
HERE=Path(__file__).resolve().parent
from scale_control import Reader,ev,consume,pack,now,PER,read,write
from metrics import evaluate

class MultiReader(Reader):
    def __init__(self,label):
        scale,window=label.split('-')[-2:]
        super().__init__('ordinary',scale,'5' if window=='multi' else window)
        if window=='multi':
            params=self.quick.det.getDetectorParameters();params.adaptiveThreshWinSizeMin=5;params.adaptiveThreshWinSizeMax=9;params.adaptiveThreshWinSizeStep=4
            self.quick.det.setDetectorParameters(params)

MODES=['ordinary-1.5-5','ordinary-2-9','ordinary-1.5-multi']
def dev():
    os.sched_setaffinity(0,{12});cv2.setNumThreads(1);out={}
    for l,ms in ev.LEVELS:
        arr={m:np.zeros(6,'i') for m in MODES}
        for d in sorted((HERE.parent/'captures/dev').glob('*')):
            gt=read(d/'truth.json')
            with np.load(d/'obs.npz') as z:frames=z['raw'+str(l)];ts=z['centers']
            for m in MODES:
                op=MultiReader(m);front=ev.Front('prehead');rgb=[]
                for raw,t in zip(frames,ts):
                    low=cv2.cvtColor(front.process(raw,t,l,ms),cv2.COLOR_RGB2GRAY);rgb.append(op.step(low,low))
                totals,_,seen=evaluate(gt,rgb)
                for g,s in zip(gt,seen):
                    for tag in g:
                        if not tag['eligible']:continue
                        ix=0 if tag['side_px']<35 else 2
                        arr[m][ix]+=1;arr[m][ix+1]+=int(tag['id'] in s['useful'])
                arr[m][4]+=int(totals[6]);arr[m][5]+=int(totals[5])
        out[l]={m:v.tolist() for m,v in arr.items()}
    write(HERE/'multiwindow-dev.json',out)

def live():
    root=HERE/'independent'
    while not (root/'completed.json').exists():time.sleep(2)
    os.sched_setaffinity(0,{10});cv2.setNumThreads(1);ctx=mp.get_context('spawn')
    key=secrets.token_bytes(32);sid=secrets.token_hex(8)
    folder=root/'multi-receipts';folder.mkdir(exist_ok=True)
    inbox,tx=ctx.Pipe(duplex=False);rx,outbox=ctx.Pipe(duplex=False)
    worker=ctx.Process(target=consume,args=(inbox,outbox,key,sid,folder/(sid+'.jsonl')));worker.start()
    inbox.close();outbox.close();assert rx.recv_bytes(32)==b'ready';rows=[]
    for i,sp in enumerate(read(root/'design.json')['clips']):
        keyid=sp['clip_id'];d=root/'images'/keyid
        if not read(d/'complete.json')['available']:continue
        with np.load(d/'obs.npz') as z:clock=z['centers'];v={l:z['raw'+str(l)] for l in [200,1000]}
        for li,(l,ms) in enumerate([(200,12),(1000,8)]):
            order=(i+li)%3
            for m in MODES[order:]+MODES[:order]:
                det=MultiReader(m);cam=ev.Front('prehead');events=[];start=now()+8_000_000
                for j,(raw,t) in enumerate(zip(v[l],clock)):
                    plan=start+int(j*PER);delay=plan-now()
                    if delay>0:time.sleep(delay/1e9)
                    at=now();low=cv2.cvtColor(cam.process(raw,t,l,ms),cv2.COLOR_RGB2GRAY);prepared=now()
                    objects=det.step(low,low);detected=now();end=plan+int(PER)
                    pkt=pack(dict(session=sid,stream=f'{keyid}/{l}/{m}',frame=j,scheduled=plan,deadline=end,detections=objects),key)
                    tx.send_bytes(pkt);ack=__import__('json').loads(rx.recv_bytes(65536))
                    events.append(dict(slot=j,scheduled=plan,arrival=at,prepared=prepared,detected=detected,ack=ack,
                         timely=ack['status']=='applied' and ack['committed_ns']<=end,outputs=objects,
                         raw_bytes=raw.nbytes,report_bytes=len(pkt),tiles=[(0,0,384,216)]))
                rows.append(dict(clip=keyid,light=l,mode=m,events=events))
        print('multi signed',keyid,flush=True)
    tx.close();worker.join(timeout=10);rx.close();assert worker.exitcode==0
    write(folder/(sid+'-events.json'),dict(session=sid,records=rows));write(root/'multi-completed.json',dict(session=sid))
if __name__=='__main__':
    if sys.argv[1]=='dev':dev()
    else:live()
