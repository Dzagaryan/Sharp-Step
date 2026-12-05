"""One real monotonic 30 Hz producer; the independent process reads every full RGB payload."""
from develop import *
from oldval import windows,get_input,encode
from publish import Link
sys.path.insert(0,str(Path(__file__).resolve().parent))
from adaptive import Adaptive
import csv,gc,queue,threading,zlib,resource
def replay(arm,cohort):
    cpu_spec=os.environ.get('BENCH_CORES','2,4,6,7'); cores=[int(i) for i in cpu_spec.split(',')]
    os.sched_setaffinity(0,set(cores));cv2.setNumThreads(1)
    cfg=json.loads((HERE/'settings.json').read_text())[arm]
    variant=os.environ.get('TRAIN_THREADS') if cohort=='train' else None
    if variant:cfg=dict(cfg,threads=int(variant),pin=os.environ.get('PIN')=='1')
    cfg=dict(cfg,cores=cores)
    tag=f'{arm}-t{variant}'+os.environ.get('TRAIN_TAG','') if variant else arm
    events=[];gold={}
    keys=list(windows())
    block=os.environ.get('BENCH_BLOCK'); blocktag='-b'+block if block is not None else ''
    if block is not None and cohort=='val':keys=keys[10*int(block):10*(int(block)+1)]
    if cohort=='train':
        keys=[('0001',38),('0012',38)]
    for ix,(key,st) in enumerate(keys):
        for j,(l,ms) in enumerate(LEVELS.items()):
            if cohort=='val':
                raw,ts,_,_=get_input(key,st,l,ms)
            else:
                with np.load(SRC/'images'/key/f'{st}.npz') as ar:
                    raw=np.stack([mosaic(v) for v in ar[f'raw_{l}_{ms}'][-12:]])
            fmt='u16le' if (ix+j)%2==0 else 'csi2'
            events.extend([(key,st,l,ms,k,fmt,encode(v,fmt)) for k,v in enumerate(raw)])
    link=Link();engine=Adaptive(arm,**cfg)
    for i in range(5):engine.process(events[i][-1],i,events[i][2],events[i][3],lambda *unused:None,events[i][-2])
    engine.reset();ready=queue.Queue();depth=[]
    anchor=time.perf_counter_ns()+40_000_000
    def produce():
        for i,event in enumerate(events):
            due=anchor+round(i*1e9/30)
            delay=(due-time.perf_counter_ns())*1e-9
            if delay>0:time.sleep(delay)
            born=time.perf_counter_ns();ready.put((i,event,due,born));depth.append(ready.qsize())
    gc.collect();gc.disable();thr=threading.Thread(target=produce);rows=[];thr.start()
    startcpu=time.process_time()
    stored={}
    for _ in events:
        i,(key,st,l,ms,j,fmt,payload),due,born=ready.get();tic=time.perf_counter_ns()
        if j==0:engine.reset()
        link.begin(i,born,1000/30);engine.born=born;engine.deadline=link.deadline;rec={}
        def sink(f,s,rgb):
            at,crc=link.send(f,s,rgb)
            assert crc==zlib.crc32(rgb)
            tag='base_refit' if s=='base' else 'rgb'
            if cohort=='val':stored.setdefault((key,st,l,tag),[]).append((j,rgb))
            rec[s]=(at,crc,tag)
        stages=engine.process(payload,i,l,ms,sink,fmt)
        last=list(rec.values())[-1];first=list(rec.values())[0]
        accepted=[t for t in (first,last) if t[0]<=link.deadline]
        chosen=accepted[-1][2] if accepted else 'none'
        assert (link.selected=='none')==(chosen=='none')
        rows.append(dict(key=key,start=st,l=l,ms=ms,j=j,i=i,format=fmt,queue_ms=(tic-born)/1e6,jitter_ms=(born-due)/1e6,first_ms=(first[0]-born)/1e6,final_ms=(last[0]-born)/1e6,final_due_ms=(last[0]-due)/1e6,first_crc=first[1],final_crc=last[1],chosen=chosen,emitted=int('candidate' in rec),**stages))
    thr.join();engine.close();link.close();gc.enable()
    end=time.perf_counter_ns();endcpu=time.process_time()
    dest=HERE/'clocks';dest.mkdir(exist_ok=True)
    with (dest/f'{cohort}-{tag}{os.environ.get("CLOCK_TAG","")}{blocktag}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    info=dict(wall_s=(end-anchor)/1e9,process_cpu_s=endcpu-startcpu,queue_max=max(depth),n=len(rows),affinity=sorted(os.sched_getaffinity(0)),head=dict(cfg),loads=os.getloadavg(),summary={})
    for l in LEVELS:
        v=[r for r in rows if r['l']==l];info['summary'][l]=dict(full_ontime=sum(r['chosen']==arm for r in v),any_ontime=sum(r['chosen']!='none' for r in v),q_final=np.quantile([r['final_ms'] for r in v],[.5,.95,.99]).tolist())
    (dest/f'{cohort}-{tag}{os.environ.get("CLOCK_TAG","")}{blocktag}.json').write_text(json.dumps(info,indent=1)+'\n');print(info,flush=True)
    if cohort=='val':
        for (key,st,l,method),imgs in stored.items():
            dest=HERE/('observed'+os.environ.get('CLOCK_TAG',''))/arm/key/f'{st}-{l}-{method}.npy'
            dest.parent.mkdir(exist_ok=True,parents=True);np.save(dest,np.stack([a for _,a in imgs]));np.save(dest.with_suffix('.idx.npy'),np.asarray([j for j,_ in imgs],dtype=int))

if __name__=='__main__':replay('rgb',sys.argv[1])
