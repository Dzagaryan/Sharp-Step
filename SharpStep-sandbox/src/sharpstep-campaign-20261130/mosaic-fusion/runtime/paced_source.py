"""One continuous native-clock RAW12 producer and a serial image dispatcher, separate full RGB receiver."""
import argparse,csv,json,os,queue,resource,threading,time,zlib,gc
import cv2,numpy as np,torch
from camera import Camera,HERE,SETTINGS
from publish import Link
from oldval import windows,get_input,encode
from summary import summarize
def cpu_child():
    r=resource.getrusage(resource.RUSAGE_CHILDREN);return r.ru_utime+r.ru_stime
def replay(args):
    os.sched_setaffinity(0,set(range(24,30)));cv2.setNumThreads(1)
    events=[]
    for ix,(key,start) in enumerate(windows()):
        for n,(l,ms) in enumerate(SETTINGS):
            raw,ts,_,(clk,arr,w)=get_input(key,start,l,ms);fmt='csi2' if (ix+n)%2 else 'u16le'
            # The captured input before this disjoint old window is needed only to initialize the measured gyro.
            idx=max(0,np.searchsorted(arr,ts[0]-.05,side='right')-1)
            for j,t in enumerate(ts):
                end=np.searchsorted(arr,t+ms/2000,side='right')
                imu=list(zip(clk[idx:end],arr[idx:end],w[idx:end]));idx=end
                events.append((key,start,j,l,ms,float(t),fmt,encode(raw[j],fmt),imu))
    gold={}
    for v in csv.DictReader(open(HERE/(args.quality+'.csv'))):
        gold[v['key'],int(v['start']),int(v['light']),int(v['j'])]=(float(v['base_db']),float(v['final_db']),int(v['base_crc']) if 'base_crc' in v else None,int(v['final_crc']) if 'final_crc' in v else None)
    started=time.perf_counter_ns();link=Link();torch.set_num_threads(2);cam=Camera(max_past=args.past,workers=4,registration=args.registration)
    for i in range(4):
        for k in range(7):
            t=(i*7+k)*.005
            cam.push_imu(t,t,(.1,.05,-.2))
        cam.process(events[i][7],i,.005+i*.03,50,20,lambda *unused:None,fmt=events[i][6])
    cam.reset();startup=(time.perf_counter_ns()-started)*1e-6
    ready=queue.Queue();depth=[]
    def producer():
        for i,event in enumerate(events):
            due=anchor+round(i*1e9/30)
            remaining=(due-time.perf_counter_ns())*1e-9
            if remaining>0:time.sleep(remaining)
            stamp=time.perf_counter_ns()
            ready.put((i,event,due,stamp));depth.append(ready.qsize())
    pauses=[];starts={}
    def monitor(phase,info):
        gen=info['generation'];now=time.perf_counter_ns()
        if phase=='start':starts[gen]=now
        else:pauses.append((gen,starts[gen],now))
    gc.collect();gc.callbacks.append(monitor)
    if args.no_gc:gc.disable()
    anchor=time.perf_counter_ns()+20_000_000
    thread=threading.Thread(target=producer)
    tic_cpu=time.process_time();tic_child=cpu_child();thread.start();rows=[]
    for _ in events:
        i,(key,start,j,l,ms,t,fmt,payload,imu),due,born=ready.get()
        begin=time.perf_counter_ns();localcpu=time.process_time_ns()
        if j==0:cam.reset()
        for stamp,arrival,omega in imu:cam.push_imu(stamp,arrival,omega)
        receives=[]
        def publish(frame,kind,image):
            assert frame==i
            at,crc=link.send(frame,kind,image)
            receives.append((kind,at,crc,image))
        link.begin(i,born,1000/30)
        rr=cam.process(payload,i,t,l,ms,publish,fmt)
        assert [x[0] for x in receives]==['base','candidate']
        assert all(zlib.crc32(x[3])==x[2] for x in receives)
        cpu=(time.process_time_ns()-localcpu)*1e-6
        b,c=receives[0][1],receives[1][1]
        assert link.selected==('candidate' if (c-born)<=1e9/30 else 'base' if (b-born)<=1e9/30 else 'none')
        db0,db1,crc0,crc1=gold[key,start,l,j]
        if crc0 is not None:assert (receives[0][2],receives[1][2])==(crc0,crc1)
        rows.append(dict(key=key,start=start,light=l,ms=ms,j=j,format=fmt,cpu_ms=cpu,queue_ms=(begin-born)*1e-6,
                         producer_jitter_ms=(born-due)*1e-6,base_ready_ms=(b-born)*1e-6,final_ready_ms=(c-born)*1e-6,
                         base_due_ms=(b-due)*1e-6,final_due_ms=(c-due)*1e-6,base_work_ms=(b-begin)*1e-6,final_work_ms=(c-begin)*1e-6,
                         base_db=db0,final_db=db1,selected_33=link.selected,**rr))
    thread.join();cam.close();link.close();end=time.perf_counter_ns()
    gc.callbacks.remove(monitor);gc.enable()
    wall=(end-anchor)*1e-9;cpu=time.process_time()-tic_cpu+cpu_child()-tic_child
    with (HERE/(args.tag+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (HERE/(args.tag+'-clock.json')).write_text(json.dumps(dict(cold_start_and_4_warmups_ms=startup,n=len(rows),wall_s=wall,cpu_sec_dispatch_source_and_sink=cpu,
                      mean_cores=cpu/wall,gc_long_ms=[(g,(e-b)*1e-6,(b-anchor)*1e-9) for g,b,e in pauses if e-b>1e6],max_queue_with_current=max(depth),source_jitter_p95_ms=np.percentile([r['producer_jitter_ms'] for r in rows],95),
                      planned_deadline_33ms_candidate=int(sum(r['final_due_ms']<=1000/30 for r in rows))),indent=1)+'\n')
    summarize(args.tag)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--registration',choices=['dis','rotation'],default='dis');p.add_argument('--quality',required=True);p.add_argument('--past',type=int,default=3);p.add_argument('--no-gc',action='store_true');replay(p.parse_args())
