"""Actual signed inventory transactions for each camera setup; truth accessed by evaluator only."""
from pathlib import Path
import cv2,numpy as np,sys,multiprocessing as mp,secrets,time,os,json
import importlib.util
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('cfa_id_eval',HERE.parent/'evaluate.py')
ev=importlib.util.module_from_spec(s);s.loader.exec_module(ev)
from inventory import consume,pack,now,PER
from paths import read,write
from camera import DenseImage,Read
from metrics import evaluate,ratios

MODES=['ordinary','low-full-1','low-full-1.5','low-full-2','low-bin-1.5','high-full-1','high-full-1.5',
       'high-roi-1','low-roi-1','high-roi-1.5','low-roi-1.5','extra-high-full-1','extra-low-full-1.5']

def run(phase):
    os.sched_setaffinity(0,{10});cv2.setNumThreads(1)
    ctx=mp.get_context('spawn');sid=secrets.token_hex(8);key=secrets.token_bytes(32)
    folder=HERE/'receipts'/phase;folder.mkdir(parents=True,exist_ok=True)
    inbox,tx=ctx.Pipe(duplex=False);rx,outbox=ctx.Pipe(duplex=False)
    worker=ctx.Process(target=consume,args=(inbox,outbox,key,sid,folder/(sid+'.jsonl')));worker.start()
    inbox.close();outbox.close();assert rx.recv_bytes(32)==b'ready'
    records=[]
    try:
        cases=sorted((HERE/'captures'/phase).glob('*'))
        for mreq,d in enumerate(cases):
            while not (d/'complete.json').exists():time.sleep(.4)
            if read(d/'complete.json').get('available',True)==False:continue
            base=HERE.parent/'captures'/phase/d.name
            with np.load(d/'raw.npz') as z: dense={k:z[k] for k in z.files};clock=dense.pop('centers')
            with np.load(base/'obs.npz') as z:ordinary={l:z['raw'+str(l)] for l,_ in ev.LEVELS}
            for li,(l,ms) in enumerate(ev.LEVELS):
                modes=MODES.copy()
                if phase!='dev':modes=read(HERE/'frozen.json')['methods']
                order=(mreq*5+li*3)%len(modes);modes=modes[order:]+modes[:order]
                for label in modes:
                    mode=label.removeprefix('extra-');extra=mode!=label
                    if mode=='ordinary':
                        isp=ev.Front('prehead');det=ev.Revalidate();raws=ordinary[l]
                    else:
                        isp=DenseImage();det=Read(mode);raws=dense[('extra' if extra else 'equal')+str(l)]
                    events=[];start=now()+8_000_000;stream=f'{d.name}/{l}/{label}'
                    for j,(raw,t) in enumerate(zip(raws,clock)):
                        plan=start+int(j*PER);delay=plan-now()
                        if delay>0:time.sleep(delay/1e9)
                        arrival=now()
                        if mode=='ordinary':
                            rgb=isp.process(raw,t,l,ms);prepared=now();objects=det.step(rgb);tiles=None
                        else:
                            high,low=isp.step(raw,l*ms/8*(1 if extra else .25),'bin' in mode)
                            prepared=now();objects=det.step(high,low);tiles=det.roi_log
                        detected=now();end=plan+int(PER)
                        msg=dict(session=sid,stream=stream,frame=j,scheduled=plan,deadline=end,detections=objects)
                        packet=pack(msg,key);tx.send_bytes(packet);ack=json.loads(rx.recv_bytes(65536))
                        events.append(dict(slot=j,scheduled=plan,arrival=arrival,prepared=prepared,detected=detected,ack=ack,
                            timely=ack['status']=='applied' and ack['committed_ns']<=end,outputs=objects,tiles=tiles,
                            raw_bytes=raw.nbytes,report_bytes=len(packet)))
                    records.append(dict(clip=d.name,light=l,mode=label,events=events))
            print('signed',phase,d.name,flush=True)
    finally:
        tx.close();worker.join(timeout=10);rx.close()
        if worker.is_alive():worker.terminate();worker.join()
    assert worker.exitcode==0
    write(folder/(sid+'-events.json'),dict(session=sid,records=records))
    write(HERE/(phase+'-session.json'),dict(session=sid))
if __name__=='__main__':run(sys.argv[1])
