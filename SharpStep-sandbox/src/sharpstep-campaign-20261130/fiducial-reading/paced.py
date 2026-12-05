"""Actual monotonic 30Hz raw-byte publication, one-slot handoff, current-frame ID and deadlines."""
import os,time,threading,sys
import cv2,numpy as np,torch
from paths import H,read,write
from reader import Reader
from processing import runtime,process,MODES
from metrics import evaluate,ratios,COLS
tick=time.perf_counter_ns;PER=1000000000/30
def stream(frames,center,light,m,cfg,multi,truth):
 t=tick();inst=runtime(m);reader=Reader(cfg,multi);init=(tick()-t)/1e6
 cond=threading.Condition();slot=[None];end=[False];rows=[dict(frame=i,status='pending') for i in range(len(frames))]
 def send():
  start=tick()+10_000_000
  for i,q in enumerate(frames):
   planned=start+int(i*PER);delay=(planned-tick())/1e9
   if delay>0:time.sleep(delay)
   with cond:
    arrival=tick();rows[i].update(planned=planned,received=arrival)
    if slot[0] is not None:rows[slot[0]]['status']='replaced_in_queue'
    slot[0]=i;cond.notify_all()
  with cond:end[0]=True;cond.notify_all()
 producer=threading.Thread(target=send);producer.start()
 while True:
  with cond:
   while slot[0] is None and not end[0]:cond.wait()
   if slot[0] is None and end[0]:break
   i=slot[0];slot[0]=None
  st=tick();image=process(m,inst,frames[i],light,center[i]);rt=tick();out=reader.step(image);done=tick()
  rec=rows[i];rec.update(started=st,restored=rt,reported=done,status='timely' if done-rec['planned']<=PER else 'late',detections=out)
 producer.join()
 assert all(r['status'] in ['timely','late','replaced_in_queue'] for r in rows)
 pred=[r.get('detections',[]) if r['status']=='timely' else [] for r in rows];scores=evaluate(truth,pred)[0]
 return dict(init_ms=init,rows=rows,score=scores.tolist())
def main():
 os.sched_setaffinity(0,{29});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 d=read(H/'frozen.json')
 if sys.argv[1]=='dev':
  keys=['0001','0012','0018'];phase='dev';arms=[d['chosen'][m] for m in MODES]
 else:
  keys=[f'{i:04d}' for i in range(1,31,3)];phase='fresh';arms=[d['classical'],d['network'],d['chosen']['raw'],'raw/stock/0']
 # First model-load and cold invocation retained; preloading occurs outside the incoming byte path.
 acc={a:[] for a in arms}
 for i,key in enumerate(keys):
  folder=H/'captures'/phase/key
  while not (folder/'complete.json').exists():time.sleep(.4)
  if not read(folder/'complete.json')['available']:continue
  gt=read(folder/'truth.json')
  with np.load(folder/'observations.npz')as z:frame={l:z['raw'+str(l)] for l in (50,200)};center=z['centers']
  for l in (50,200):
   for j in range(len(arms)):
    arm=arms[(i+j)%len(arms)];m,c,mu=arm.split('/');res=stream(frame[l],center,l,m,c,bool(int(mu)),gt);res.update(clip=key,light=l);acc[arm].append(res)
  print('timed',key,flush=True)
 table={}
 for a,cases in acc.items():
  flat=[r for s in cases for r in s['rows']];ok=[r for r in flat if 'reported' in r];timed=[r for r in ok if r['status']=='timely'];sums=np.sum([r['score'] for r in cases],axis=0)
  def quant(key,take):return np.quantile([key(r) for r in take],[.5,.95]).tolist() if take else None
  table[a]=dict(received=len(flat),processed=len(ok),timely=len(timed),replaced=len(flat)-len(ok),late=len(ok)-len(timed),load_p50_p95_ms=quant(lambda r:r['init_ms'],cases),
   raw_to_result_ms=quant(lambda r:(r['reported']-r['received'])/1e6,ok),planned_to_result_ms=quant(lambda r:(r['reported']-r['planned'])/1e6,ok),restore_ms=quant(lambda r:(r['restored']-r['started'])/1e6,ok),detector_ms=quant(lambda r:(r['reported']-r['restored'])/1e6,ok),queue_ms=quant(lambda r:(r['started']-r['received'])/1e6,ok),cold_receive_to_result_ms=quant(lambda r:(r['reported']-r['received'])/1e6,[r for r in ok if r['frame']==0]),arrival_jitter_ms=quant(lambda r:(r['received']-r['planned'])/1e6,flat),timely_scores=ratios(sums),timely_totals=sums.tolist())
 write(H/(phase+'-paced.json'),dict(cpu=next(l.split(':')[-1].strip() for l in open('/proc/cpuinfo') if 'model name' in l),core=29,threads=1,period_ms=PER/1e6,methods=table,episodes=acc))
if __name__=='__main__':main()
