"""One signed full-frame optical report, two independent durable inventory consumers and a frozen zone registry."""
import os,time,hmac,json,hashlib,secrets,multiprocessing as mp
import cv2,numpy as np
from paths import H,read,write,digest
from inventory_frontend import InventoryReader
from metrics import evaluate,ratios
PER=1_000_000_000/30;now=time.perf_counter_ns
def pack(msg,key):
 body=json.dumps(msg,separators=(',',':'),sort_keys=True,allow_nan=False).encode();return hmac.digest(key,body,'sha256')+body
def worker(a,b,arm,secret,session,registry,outfile):
 os.sched_setaffinity(0,{26 if arm=='global' else 27});last={};done=set()
 with outfile.open('x') as out:
  b.send_bytes(b'ready')
  while True:
   try:packet=a.recv_bytes(65536)
   except EOFError:break
   received=now();body=packet[32:];status='bad_signature';new=[];filtered=[];allowed=[]
   if hmac.compare_digest(packet[:32],hmac.digest(secret,body,'sha256')):
    q=json.loads(body);st=q['station'];stream=q['stream'];fid=q['frame'];reads=q['objects']
    if q['session']!=session or st not in registry['station_zone'] or stream.split('/')[0]!=st:status='invalid_origin'
    elif fid<=last.get(stream,-1):status='duplicate'
    elif not q['scheduled']<=received<=q['deadline'] or q['deadline']-q['scheduled']>PER+1:status='late'
    elif len({p['id'] for p in reads})!=len(reads) or not all(0<=p['id']<587 and np.shape(p['corners'])==(4,2) and np.isfinite(p['corners']).all() for p in reads):status='invalid_objects'
    else:
     status='applied';last[stream]=fid;zone=registry['station_zone'][st]
     for obj in reads:
      idx=obj['id']
      if arm=='zone' and idx not in registry['issued'][zone]:filtered.append(idx);continue
      allowed.append(idx);entry=stream,idx
      if entry in done:continue
      done.add(entry);new.append(idx);out.write(json.dumps(dict(session=session,station=st,stream=stream,zone=zone,frame=fid,id=idx,corners=obj['corners'],received_ns=received,packet_sha256=hashlib.sha256(packet).hexdigest()))+'\n')
     if new:out.flush();os.fsync(out.fileno())
   b.send_bytes(json.dumps(dict(status=status,added=new,filtered=filtered,allowed=allowed,received=received,committed=now())).encode())
 a.close();b.close()
def evaluator(obj,gt,meta):
 p=np.mean(obj['corners'],axis=0);err=[float(np.linalg.norm(p-np.mean(g['corner'],axis=0))) for g in gt];j=int(np.argmin(err));m=meta[j]
 if err[j]>max(4.,.25*gt[j]['side_px']) or obj['id']!=m['nearest']:return 'unmatched'
 return m['category']
def main():
 os.sched_setaffinity(0,{29});cv2.setNumThreads(1)
 while len(list((H/'captures/zone').glob('*/complete.json')))<30:time.sleep(.4)
 registry=read(H/'issuance.json');assert digest(H/'issuance.json')==read(H/'zone-frozen.json')['issuance']
 dest=H/'zone-host';dest.mkdir(exist_ok=True);ctx=mp.get_context('spawn');secret=secrets.token_bytes(32);sid=secrets.token_hex(8);peers={}
 for name in ['global','zone']:
  r,tx=ctx.Pipe(duplex=False);rx,w=ctx.Pipe(duplex=False);ledger=dest/(sid+'-'+name+'.jsonl')
  proc=ctx.Process(target=worker,args=(r,w,name,secret,sid,registry,ledger));proc.start();r.close();w.close();assert rx.recv_bytes(32)==b'ready';peers[name]=(proc,tx,rx,ledger)
 def send(q,i):
  packet=pack(q,secret);order=['zone','global'] if i%2 else ['global','zone']
  for nm in order:peers[nm][1].send_bytes(packet)
  return {nm:json.loads(peers[nm][2].recv_bytes(65536)) for nm in order}
 records=[]
 for s in read(H/'zone-design.json')['clips']:
  k=s['clip_id'];d=H/'captures/zone'/k
  if not read(d/'complete.json')['available']:continue
  gt=read(d/'truth.json');meta=read(H/'zone-evaluator'/(k+'.json'))
  with np.load(d/'observations.npz')as z:raw={l:z['raw'+str(l)] for l in [50,200]};ts=z['centers']
  for l,x in raw.items():
   for radius in ([0,2] if (int(k)+l)%2 else [2,0]):
    camera=InventoryReader(radius);start=now()+10_000_000;pred={'global':[],'zone':[]};events=[];stream=f'{k}/{l}/{radius}'
    for i,(rgb,t) in enumerate(zip(x,ts)):
     plan=start+int(i*PER);delay=(plan-now())/1e9
     if delay>0:time.sleep(delay)
     arrival=now();obs=camera.step(rgb,t,l);q=dict(session=sid,station=k,stream=stream,frame=i,scheduled=plan,deadline=plan+int(PER),objects=obs);ack=send(q,i);ended=now()
     cat={str(p['id']):evaluator(p,gt[i],meta) for p in obs}
     for nm,v in ack.items():
      v['timely']=bool(v['status']=='applied' and v['committed']<=q['deadline']);pred[nm].append([p for p in obs if p['id'] in v['allowed']] if v['timely'] else [])
     events.append(dict(frame=i,raw_received=arrival,planned=plan,ack_back=ended,objects=obs,category=cat,consumers=ack))
    records.append(dict(station=k,light=l,radius=radius,stream=stream,events=events,scores={nm:evaluate(gt,seq)[0].tolist() for nm,seq in pred.items()}))
  print('committed',k,flush=True)
 for proc,tx,rx,ledger in peers.values():tx.close();proc.join(timeout=10);rx.close();assert proc.exitcode==0
 tab={}
 for rad in [0,2]:
  for nm in ['global','zone']:
   cases=[r for r in records if r['radius']==rad];ind={k:np.sum([r['scores'][nm] for r in cases if r['station']==k],axis=0).tolist() for k in {r['station'] for r in cases}}
   rows=[(e,e['consumers'][nm]) for r in cases for e in r['events']];counts={kind:sum(e['category'][str(code)]==kind for e,v in rows for code in v['added']) for kind in ['valid','in_foil','out_foil','unmatched']}
   # Two different frames accepting the same ID in the same scan; diagnostic requiring temporal repeat.
   repeat={k:0 for k in counts}
   for r in cases:
    seen={}
    for e in r['events']:
     rec=e['consumers'][nm]
     if not rec['timely']:continue
     for code in rec['allowed']:seen.setdefault(code,[]).append(e['category'][str(code)])
    for cats in seen.values():
     if len(cats)>=2:repeat[cats[0]]+=1
   opaque='positive_macro';key=f'{nm}/{rad}';tab[key]=dict(individual=ind,macro=np.mean([v[1]/v[0] for v in ind.values() if v[0]]),overall=ratios(np.sum(list(ind.values()),axis=0)),offered=len(rows),applied_in_time=sum(v['timely'] for e,v in rows),added=counts,two_frame_repeat_additions=repeat,blocked=sum(len(v['filtered']) for e,v in rows),raw_to_commit_p50_p95=np.quantile([(v['committed']-e['raw_received'])/1e6 for e,v in rows],[.5,.95]).tolist())
   n_ledger=sum(1 for line in peers[nm][3].open() if json.loads(line)['stream'].split('/')[-1]==str(rad));assert n_ledger==sum(counts.values())
 from analyze import compare
 write(H/'zone-host-raw.json',dict(session=sid,receivers={k:str(v[3].relative_to(H)) for k,v in peers.items()},records=records))
 write(H/'zone-results.json',dict(assigned=30,available=len({r['station'] for r in records}),kind='same payload via two actual local processes, durable first-observation records',methods=tab,zone_minus_global={str(r):compare(tab,'global/'+str(r),'zone/'+str(r))['useful'] for r in [0,2]}))
if __name__=='__main__':main()
