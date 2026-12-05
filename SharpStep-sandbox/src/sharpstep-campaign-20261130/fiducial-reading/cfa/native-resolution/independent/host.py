"""Run four frozen readers through the separate signed local inventory process."""
from pathlib import Path
import multiprocessing as mp,time,os,sys,cv2,numpy as np,secrets,json
HERE=Path(__file__).resolve().parent
# Prevent shadowing the development host imported by the frozen scale-control module.
sys.path.insert(0,str(HERE.parent))
from scale_control import Reader,ev,consume,pack,now,PER,read,write
MODES=['ordinary-1.5-5','ordinary-2-9','ordinary-1.5-9','ordinary-3-9']

def main():
    os.sched_setaffinity(0,{10});cv2.setNumThreads(1);ctx=mp.get_context('spawn')
    key=secrets.token_bytes(32);sid=secrets.token_hex(8)
    folder=HERE/'receipts';folder.mkdir(exist_ok=True)
    inbox,tx=ctx.Pipe(duplex=False);rx,outbox=ctx.Pipe(duplex=False)
    worker=ctx.Process(target=consume,args=(inbox,outbox,key,sid,folder/(sid+'.jsonl')));worker.start()
    inbox.close();outbox.close();assert rx.recv_bytes(32)==b'ready'
    records=[]
    for i,sp in enumerate(read(HERE/'design.json')['clips']):
        keyid=sp['clip_id'];dest=HERE/'images'/keyid
        while not (dest/'complete.json').exists():time.sleep(.5)
        if not read(dest/'complete.json')['available']:continue
        with np.load(dest/'obs.npz') as z:clock=z['centers'];v={l:z['raw'+str(l)] for l in [200,1000]}
        for li,(l,ms) in enumerate([(200,12),(1000,8)]):
            order=(i+li)%4
            for mode in MODES[order:]+MODES[:order]:
                _,scale,win=mode.split('-');det=Reader('ordinary',scale,win);cam=ev.Front('prehead')
                start=now()+8_000_000;events=[]
                for j,(raw,t) in enumerate(zip(v[l],clock)):
                    plan=start+int(j*PER);delay=plan-now()
                    if delay>0:time.sleep(delay/1e9)
                    arr=now();img=cv2.cvtColor(cam.process(raw,t,l,ms),cv2.COLOR_RGB2GRAY);prepared=now()
                    objects=det.step(img,img);detected=now();end=plan+int(PER)
                    pkt=pack(dict(session=sid,stream=f'{keyid}/{l}/{mode}',frame=j,scheduled=plan,deadline=end,detections=objects),key)
                    tx.send_bytes(pkt);ack=json.loads(rx.recv_bytes(65536))
                    events.append(dict(slot=j,scheduled=plan,arrival=arr,prepared=prepared,detected=detected,ack=ack,
                                       timely=ack['status']=='applied' and ack['committed_ns']<=end,outputs=objects,
                                       raw_bytes=raw.nbytes,report_bytes=len(pkt),tiles=[(0,0,384,216)]))
                records.append(dict(clip=keyid,light=l,mode=mode,events=events))
        print('signed',keyid,flush=True)
    tx.close();worker.join(timeout=10);rx.close();assert worker.exitcode==0
    write(folder/(sid+'-events.json'),dict(session=sid,records=records));write(HERE/'completed.json',dict(session=sid))
if __name__=='__main__':main()
