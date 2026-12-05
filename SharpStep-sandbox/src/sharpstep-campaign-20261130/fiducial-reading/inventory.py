"""Authenticated host inventory receiver operating on signed camera reports over two local anonymous kernel pipes."""
import os,multiprocessing as mp,hmac,hashlib,time,json,secrets
from pathlib import Path
import numpy as np,cv2,torch
from paths import H,read,write
from cheap import Quick
from processing import runtime,process
from metrics import evaluate,ratios
PER=1_000_000_000/30;now=time.perf_counter_ns
def pack(payload,key):
 body=json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
 return hmac.digest(key,body,'sha256')+body
def consume(inbox,outbox,key,session,ledger):
 os.sched_setaffinity(0,{28});seen=set();seq={};outbox.send_bytes(b'ready')
 with ledger.open('x') as out:
  while True:
   try:msg=inbox.recv_bytes(65536)
   except EOFError:break
   if not msg:break
   received=now();sig,body=msg[:32],msg[32:];status='bad_signature';new=[];q=None
   if hmac.compare_digest(sig,hmac.digest(key,body,'sha256')):
    q=json.loads(body);stream=q['stream'];idx=q['frame'];detections=q['detections'];status='applied'
    if q['session']!=session:status='bad_session'
    elif idx<=seq.get(stream,-1):status='duplicate'
    elif not q['scheduled']<=received<=q['deadline'] or q['deadline']-q['scheduled']>PER+1:status='late'
    elif len({s['id'] for s in detections})!=len(detections) or any(not(0<=s['id']<587 and np.shape(s['corners'])==(4,2) and np.isfinite(s['corners']).all()) for s in detections):status='bad_payload'
    else:
     seq[stream]=idx
     for obj in detections:
      entry=(stream,obj['id'])
      if entry in seen:continue
      seen.add(entry);new.append(obj['id'])
      record=dict(session=session,stream=stream,frame=idx,id=obj['id'],corners=obj['corners'],received_ns=received,packet_sha256=hashlib.sha256(msg).hexdigest())
      out.write(json.dumps(record)+'\n')
     if new:out.flush();os.fsync(out.fileno())
   ack=dict(status=status,ids=new,received_ns=received,committed_ns=now());outbox.send_bytes(json.dumps(ack).encode())
 inbox.close();outbox.close()
def main():
 import sys
 from inventory_frontend import InventoryReader
 portable=sys.argv[1] if len(sys.argv)>1 else None
 if portable not in (None,'strict','two'):raise ValueError('Use strict or two for the compact classical receiver')
 d=read(H/'deadline-results.json');assert d['classical_vs_stock']['pass'];arm=d['classical'];m,c=arm.split('/')
 phase='geometry' if portable else 'deadline';first=61 if portable else 1
 if portable:arm='pre-head + checked LK, birth radius '+('0' if portable=='strict' else '2')
 os.sched_setaffinity(0,{29});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 ctx=mp.get_context('spawn');inbox,tx=ctx.Pipe(duplex=False);rx,outbox=ctx.Pipe(duplex=False);key=secrets.token_bytes(32);sid=secrets.token_hex(8)
 runs=H/'receiver';runs.mkdir(exist_ok=True);ledger=runs/(sid+'.jsonl')
 child=ctx.Process(target=consume,args=(inbox,outbox,key,sid,ledger));child.start();inbox.close();outbox.close();assert rx.recv_bytes(100)==b'ready';rows=[];cases=[]
 def exchange(packet):tx.send_bytes(packet);return json.loads(rx.recv_bytes(65536))
 checks={};xt=now();probe=dict(session=sid,stream='selftest',frame=0,scheduled=xt,deadline=xt+int(PER),detections=[])
 valid=pack(probe,key);checks['altered']=exchange(bytes([valid[0]^1])+valid[1:])['status'];checks['valid']=exchange(valid)['status'];checks['duplicate']=exchange(valid)['status']
 stale=dict(probe,stream='old',scheduled=xt-2*int(PER),deadline=xt-int(PER));checks['stale']=exchange(pack(stale,key))['status']
 assert list(checks.values())==['bad_signature','applied','duplicate','late']
 for ordinal in range(first,first+30,3):
  k=f'{ordinal:04d}';folder=H/'captures'/phase/k
  if not read(folder/'complete.json')['available']:continue
  gt=read(folder/'truth.json')
  with np.load(folder/'observations.npz')as z:raw={l:z['raw'+str(l)] for l in [50,200]};ts=z['centers']
  for l,frames in raw.items():
   camera=InventoryReader(0 if portable=='strict' else 2) if portable else runtime(m);det=None if portable else Quick(c);start=now()+10_000_000;pred=[]
   for i,(rgb,t) in enumerate(zip(frames,ts)):
    plan=start+int(i*PER);delay=(plan-now())/1e9
    if delay>0:time.sleep(delay)
    raw_arrival=now();outs=camera.step(rgb,t,l) if portable else det.step(process(m,camera,rgb,l,t));packet=pack(dict(session=sid,stream=f'{k}/{l}',frame=i,scheduled=plan,deadline=plan+int(PER),detections=outs),key)
    ack=exchange(packet);ack_at=now();in_time=ack['status']=='applied' and ack['committed_ns']<=plan+PER
    rows.append(dict(clip=k,light=l,frame=i,raw_received_ns=raw_arrival,planned_ns=plan,ack_ns=ack_at,**ack,timely_apply=in_time));pred.append(outs if in_time else [])
   cases.append(evaluate(gt,pred)[0])
 tx.close();child.join(timeout=10);rx.close();assert child.exitcode==0
 ledger_rows=[json.loads(line) for line in ledger.read_text().splitlines()];false=0
 for v in ledger_rows:
  clip,light=v['stream'].split('/');tags=read(H/'captures'/phase/clip/'truth.json')[v['frame']];expected=[a for a in tags if not a['absent'] and a['id']==v['id']]
  false+=not(expected and np.linalg.norm(np.mean(v['corners'],0)-np.mean(expected[0]['corner'],0))<=max(4.,.25*expected[0]['side_px']))
 q=lambda x:np.quantile(x,[.5,.95]).tolist()
 name='inventory-'+portable+'.json' if portable else 'inventory-results.json'
 write(H/name,dict(arm=arm,source='physical host replay of rendered native Go2 RGB',ledger=str(ledger.relative_to(H)),checks=checks,pipe='separate anonymous OS pipes, length-framed messages, HMAC-SHA256',reports=len(rows),applied_in_time=sum(r['timely_apply'] for r in rows),inventory_actions=len(ledger_rows),false_inventory_actions=int(false),distinct_printed_ids=len({v['id'] for v in ledger_rows}),committed_p50_p95_ms=q([(r['committed_ns']-r['raw_received_ns'])/1e6 for r in rows]),ack_p50_p95_ms=q([(r['ack_ns']-r['raw_received_ns'])/1e6 for r in rows]),timely_scores=ratios(np.sum(cases,axis=0)),rows=rows))
if __name__=='__main__':main()
