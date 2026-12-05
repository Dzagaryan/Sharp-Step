"""Three OS processes: image+telemetry player; bounded estimator; actual prediction receiver."""
from stress_model import *
import multiprocessing as mp,time,traceback
def until(ns):
    while True:
        t=ns-time.monotonic_ns()
        if t<=0:return
        time.sleep(max(.00005,(t-100000)/1e9))
def worker(source,sink,ready,K):
    os.sched_setaffinity(0,{18});cv2.setNumThreads(1)
    engine=Stress();ready.send(True)
    while True:
        msg=source.recv()
        if msg is None:break
        j,old,img_t0=msg
        start=time.monotonic_ns();ids,uv=assign_fast(old);end_prior=time.monotonic_ns()
        jj,img,t,T,d,nom,current_send=source.recv()
        assert jj==j and all(d[c][-1]<=T-.0025+1e-10 for c in ('it','ct','st'))
        arrived=time.monotonic_ns();p=observed(old,img,uv,img_t0,t,T,d,K);end_lk=time.monotonic_ns()
        xy=engine.evaluate(p,d,t,T,K);end_compute=time.monotonic_ns()
        sink.send((j,nom,current_send,start,end_prior,arrived,end_lk,end_compute,ids,xy,os.getloadavg()[0]))
    sink.send(None)
def receiver(pipe,ready,split):
    os.sched_setaffinity(0,{20});dest=STRESS/'replay'/split;dest.mkdir(exist_ok=True,parents=True);rows=[]
    ready.send(True)
    while True:
        msg=pipe.recv();wall=time.monotonic_ns()
        if msg is None:break
        j,nom,sent,pr,pe,arr,lk,calc,ids,xy,load=msg
        if j<0:continue
        samples={k:float((v-nom)*1e-6) for k,v in [('published_vs_nominal',sent),('prior_begin_vs_nominal',pr),('prior_end_vs_nominal',pe),('current_received_vs_nominal',arr),('lk_done_vs_nominal',lk),('compute_done_vs_nominal',calc),('sink_vs_nominal',wall)]}
        samples.update(j=j,past_id_count=len(ids),sink_after_publish=(wall-sent)*1e-6,host_load=load)
        rows.append(samples)
        np.savez_compressed(dest/f'{j}.npz',past_id=ids,**xy)
    write(dest/'clock.json',rows)
def feed():
    split=sys.argv[1]
    if split=='test':assert read(ROUTE/'GATE.json')['passed']
    os.sched_setaffinity(0,{16});cv2.setNumThreads(1);ctx=mp.get_context('spawn')
    inp,send=ctx.Pipe(False);gr,emit=ctx.Pipe(False);wake,hello=ctx.Pipe(False);wake2,hello2=ctx.Pipe(False)
    d,K=source_data();arch=archive();ws=windows(split)
    P=ctx.Process(target=worker,args=(inp,emit,hello,K));S=ctx.Process(target=receiver,args=(gr,hello2,split));P.start();S.start();assert wake.recv() and wake2.recv()
    it=windows('train')[0];allw=[it]+ws;tzero=time.monotonic_ns()+int(.12e9);tfirst=ws[0]['clock']
    frames,idx=arch
    for i,w in enumerate(allw):
        T=w['clock'];t=w['t'][2];t0=w['t'][1];j=w['j'] if i else -1
        times=tzero+int(1e9*(T-tfirst)) if i else tzero-int(.08e9)
        im=frames[0][np.searchsorted(idx[0],w['left'][1:3])]
        cut=T-.0025;prefix={}
        for c,v in [('it','iv'),('st','legs'),('ct','cmd')]:
            a,b=np.searchsorted(d[c],[cut-.35,cut],side='right');prefix[c]=d[c][a:b].copy();prefix[v]=d[v][a:b].copy()
        prefix['ci']=np.searchsorted(d['ct'],prefix['ct'])
        until(times-int((T-t0)*1e9));send.send((j,im[0],t0))
        until(times);published=time.monotonic_ns();send.send((j,im[1],t,T,prefix,times,published))
    send.send(None);P.join(60);S.join(60);assert P.exitcode==0 and S.exitcode==0,(P.exitcode,S.exitcode)
if __name__=='__main__':feed()
