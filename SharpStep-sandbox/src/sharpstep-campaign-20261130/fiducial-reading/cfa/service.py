"""One real signed host consumer and fsync receipts on the same monotonic clock."""
from pathlib import Path
import multiprocessing as mp,sys,os,time,secrets,json
import numpy as np,cv2,torch
# Import under a unique name because earlier archives dynamically import 'evaluate'.
import importlib.util
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('cfa_fiducial_science',HERE/'evaluate.py')
ev=importlib.util.module_from_spec(s);s.loader.exec_module(ev)
from inventory import consume,pack,now,PER
from paths import read,write
from metrics import evaluate,ratios
def run(phase,profile='original'):
    assert profile in ('original','stable1','stable2','split')
    single=profile in ('stable1','split')
    os.sched_setaffinity(0,{10} if single else {10,12});cv2.setNumThreads(1);torch.set_num_threads(1 if single else 2)
    name=phase if profile=='original' else phase+'-'+profile
    hc=HERE/'captures'/phase;ctx=mp.get_context('spawn')
    key=secrets.token_bytes(32);sid=secrets.token_hex(8)
    folder=HERE/'receipts'/name;folder.mkdir(parents=True,exist_ok=True)
    ledger=folder/(sid+'.jsonl')
    inbox,tx=ctx.Pipe(duplex=False);rx,outbox=ctx.Pipe(duplex=False)
    worker=ctx.Process(target=consume,args=(inbox,outbox,key,sid,ledger));worker.start()
    inbox.close();outbox.close();assert rx.recv_bytes(32)==b'ready'
    cells=[]
    sel=read(HERE/'dev-data.json')
    persistent=None
    if profile!='original':
        persistent=ev.Front('cfa')
        first=next(d for d in sorted(hc.glob('*')) if read(d/'complete.json')['available'])
        with np.load(first/'obs.npz') as z:commission=z['raw50'][0]
        for i in range(30):persistent.process(commission,i/30,50,20)
        persistent.state.reset()
    for ix,d in enumerate(sorted(hc.glob('*'))):
        if not read(d/'complete.json')['available']:continue
        gt=read(d/'truth.json')
        with np.load(d/'obs.npz') as z:
            ts=z['centers'];samples={l:z[f'raw{l}'] for l,_ in ev.LEVELS}
        for li,(l,ms) in enumerate(ev.LEVELS):
            methods=list(ev.ARMS) if phase=='dev' else list(dict.fromkeys([sel[str(l)]['best'],'prehead','cfa']))
            if profile!='original':methods=['prehead','cfa']
            if profile=='split':methods=['prehead','split_classic','split_cfa']
            methods=methods[(ix+li)%len(methods):]+methods[:(ix+li)%len(methods)]
            for mode in methods:
                if mode.startswith('split_'):
                    from split import Split
                    front=Split(mode,persistent.state)
                elif mode=='cfa' and persistent is not None:
                    persistent.state.reset();front=persistent
                else:front=ev.Front(mode)
                # Warm the executable while keeping the first scored observation genuinely cold optically.
                if mode=='cfa' and persistent is None:
                    for r,t in zip(samples[l][:3],ts[:3]):front.process(r,float(t),l,ms)
                    front.state.reset()
                det=ev.Revalidate();start=now()+8_000_000;pred=[];events=[]
                stream=f'{d.name}/{l}/{mode}'
                for j,(raw,t) in enumerate(zip(samples[l],ts)):
                    scheduled=start+int(j*PER);delay=scheduled-now()
                    if delay>0:time.sleep(delay/1e9)
                    receive=now();rgb=front.process(raw,float(t),l,ms);prepared=now()
                    objects=front.step(rgb) if mode.startswith('split_') else det.step(rgb)
                    processed=now();deadline=scheduled+int(PER)
                    body=dict(session=sid,stream=stream,frame=j,scheduled=scheduled,deadline=deadline,detections=objects)
                    packet=pack(body,key);tx.send_bytes(packet);ack=json.loads(rx.recv_bytes(65536))
                    returned=now();ok=ack['status']=='applied' and ack['committed_ns']<=deadline
                    pred.append(objects if ok else [])
                    events.append(dict(slot=j,scheduled=scheduled,raw_received=receive,rgb_ready=prepared,
                                       id_ready=processed,ack_returned=returned,timely=ok,report_bytes=len(packet),
                                       detections=objects,ack=ack,proposal=front.proposal_log if mode.startswith('split_') else None))
                counts,slices,observed=evaluate(gt,pred)
                cells.append(dict(clip=d.name,light=l,mode=mode,counts=counts.tolist(),events=events,observed=observed))
        print('signed',phase,d.name,flush=True)
    tx.send_bytes(b'');worker.join(timeout=10);assert worker.exitcode==0
    tx.close();rx.close()
    with ledger.open() as f: durable=[json.loads(line) for line in f]
    additions=sum(len(e['ack']['ids']) for r in cells for e in r['events'])
    assert len(durable)==additions
    summary={}
    for l,_ in ev.LEVELS:
        modes=sorted({r['mode'] for r in cells if r['light']==l})
        info={}
        for m in modes:
            rows=[r for r in cells if r['mode']==m and r['light']==l]
            hits=[v['counts'] for v in rows];events=[e for r in rows for e in r['events']]
            added=[]
            for row in rows:
                for e,o in zip(row['events'],row['observed']):
                    for ident in e['ack']['ids']:
                        added.append('late' if not e['timely'] else 'false' if ident in o['false'] else 'correct+corners' if ident in o['useful'] else 'other')
            timing={k:np.quantile(v,[.5,.95,.99]).tolist() for k,v in {
                'raw_to_ack_ms':[(e['ack']['committed_ns']-e['raw_received'])/1e6 for e in events],
                'planned_to_ack_ms':[(e['ack']['committed_ns']-e['scheduled'])/1e6 for e in events],
                'raw_to_rgb_ms':[(e['rgb_ready']-e['raw_received'])/1e6 for e in events],
                'raw_to_id_ms':[(e['id_ready']-e['raw_received'])/1e6 for e in events]}.items()}
            info[m]=dict(positive_world_macro=float(np.mean([v[1]/v[0] for v in hits if v[0]])),
                pooled=ratios(np.sum(hits,0)),byworld={r['clip']:r['counts'] for r in rows},
                offered=len(events),applied_in_time=sum(e['timely'] for e in events),timing=timing,
                additions={k:added.count(k) for k in ('correct+corners','false','other','late')},signed_report_bytes=int(sum(e['report_bytes'] for e in events)))
        summary[l]=info
    write(folder/(sid+'-events.json'),dict(session=sid,runs=cells,ledger=ledger.name))
    write(HERE/(name+'-live.json'),dict(session=sid,rows=summary,durable=additions,limit_s=1/30,
            bytes_unpacked_per_frame=216*384*2,bytes_packed12_per_frame=216*384*3//2))
if __name__=='__main__':run(*sys.argv[1:])
