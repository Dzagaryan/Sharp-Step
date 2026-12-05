"""One real host clock for released observations, working algorithm and fixed 30-Hz consumer."""
from fast import *
from threading import Thread,Condition
from collections import deque
CPUS={2,4,6};CLOCK={7}
def at(t):
    while True:
        d=t-time.monotonic()
        if d<=0:return
        time.sleep(d)
class OnlineVideo:
    def __init__(self,cam,pose,guide,bank):
        self.cam,self.pose,self.guide,self.bank=cam,pose,guide,bank
        self.images=[];self.lastgray=None;self.lastj=None;self.maps=[];self.conf=[]
    def run(self,raw,j,dose=200):
        ph=optics.filter_rgb_exact.__globals__['filter_image'](raw,dose,8,'columns_exact')
        curr=cv2.cvtColor(ph,cv2.COLOR_RGB2GRAY);now=ph.astype('f4');weight=np.ones(now.shape[:2],'f4')
        if self.lastgray is not None:
            k=self.lastj
            b=pm.dis(curr,self.lastgray,self.cam.map(self.pose,j,k,4.,True));f=pm.dis(self.lastgray,curr,self.cam.map(self.pose,k,j,4.,True))
            rel=pm.inside(b)*np.exp(-.5*(np.linalg.norm(b+pm.warp(f-pm.GRID,b)-pm.GRID,axis=2)/1.25)**2)
            ms=[b]+[b+pm.warp(m-pm.GRID,b) for m in self.maps[:2]];cs=[rel]+[rel*pm.warp(c,b) for c in self.conf[:2]]
            for im,m,c in zip(self.images,ms,cs):
                aligned,w=pm.normalized(ph,im,m,c,dose);now+=w[...,None]*aligned;weight+=w
            self.maps,self.conf=ms,cs
        self.images=[ph]+self.images[:2];self.lastgray=curr;self.lastj=j
        data=np.concatenate((raw,ph,pm.byte(now/weight[...,None]),self.guide[j]),axis=-1)[None]
        return pm.nn.output(self.bank,data,dose,8)['motion'][0]
def trial(ride,win,method,bank,prior,d,rig,timethreads):
    variant='equal' if 'equal' in method else 'extra'
    data,target,ts,packs=rawdata(ride,win,variant)
    ends=np.array([q[-1] for q in packs]);dead=np.array(win['deadlines']);source=ts-ts[0];tick=dead-ts[0]
    if method=='video':
        shape(*target.shape[1:3]);cam=Camera(rig['K'],rig['fB']);sens=Sensor(d,rig,ts,prior);pose=sens.query(ts[ends]);_,ra=sens.query(ts[ends]-.008)
        g=np.stack([np.rint(np.clip(128+12*(cam.transform(a.T@b,[0,0,0],4.)-pm.GRID),0,255)).astype('u1') for a,b in zip(ra,pose[1])])
        op=OnlineVideo(cam,pose,g,bank);work=lambda a,j:op.run(a[-1],j)
    else:work=lambda a,j:fastmerge(a,200/len(a) if variant=='equal' else 200)
    condition=Condition();jobs=deque();events=[];sink=[];seen=[];received=[];start=time.monotonic()+.06
    def provide():
        os.sched_setaffinity(0,CLOCK)
        for i,x in enumerate(source):
            at(start+x)
            with condition:seen.append(i);received.append((time.monotonic()-start)*1000);condition.notify_all()
    def worker():
        os.sched_setaffinity(0,CPUS)
        for j,t in enumerate(tick):
            at(start+t)
            with condition:
                ok=len(seen)>ends[j];actual=time.monotonic()
            if not ok:continue
            if actual>start+t+1/30:continue
            a=work(data[j],j);done=time.monotonic()
            with condition:
                jobs.append((j,a,done));events.append(dict(j=j,start_ms=(actual-start-t)*1000,complete_ms=(done-start-t)*1000,cpu_job_wall_ms=(done-actual)*1000))
    def consume():
        os.sched_setaffinity(0,CLOCK);last=None;dst=np.zeros_like(target[0])
        for j,t in enumerate(tick):
            deadline=start+t+1/30;at(deadline)
            with condition:
                while jobs and jobs[0][2]<=deadline:last=jobs.popleft()
            if last:
                k,img,when=last;np.copyto(dst,img)
            else:k=None;dst.fill(0)
            written=time.monotonic();err=np.square(dst.astype('f4')-target[j]).mean()
            sink.append(dict(j=j,selected=k,fresh=k==j,response_age_ms=(None if k is None else 1000*(written-(start+source[ends[k]]))),sink_write_late_ms=(written-deadline)*1000,score_sq=float(err)))
    threads=[Thread(target=f) for f in (provide,worker,consume)]
    for q in threads:q.start()
    for q in threads:q.join()
    return dict(events=events,sink=sink,release_late_ms=(np.array(received)-1000*source).tolist(),worker_threads=timethreads)
def main():
    os.sched_setaffinity(0,CPUS);torch.set_num_threads(3);cv2.setNumThreads(3)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    bank=pm.nn.weights(841135,['motion']);prior=io.read(OLD/'prior.json');ds=io.read(P/'design.json');dd={k:io.info(k) for k in ds}
    w=ds['short'][0];a,tar,ts,q=rawdata('short',w,'extra');results={}
    from fast_scale import setup
    selected=io.read(P/'short-scale-selection.json')['scale'];best={}
    for s in (1/3,selected):
        setup(s);measure={}
        for n in (1,2,3):
            cv2.setNumThreads(n);v=[]
            for i in range(24):
                t=perf_counter_ns();im=fastmerge(a[i%len(a)],200);v.append((perf_counter_ns()-t)/1e6)
            measure[n]=np.quantile(v[4:],[.5,.95]).tolist()
        best[s]=min(measure,key=lambda k:measure[k][1]);results[s]=measure
    path=P/'paced';path.mkdir(exist_ok=True)
    io.write(path/'short-thread-times.json',dict(quantiles=results,selected=best))
    x=np.zeros((1,364,480,11),'u1')
    for _ in range(5):pm.nn.output(bank,x,200,8)
    for ride in ('short','long'):
        for index in (0,4,8) if ride=='short' else (0,4,8,12):
            win=ds[ride][index];seq=['video','fast_extra','fast_equal','selected_extra','selected_equal'];seq=seq[index//4%5:]+seq[:index//4%5]
            for m in seq:
                s=selected if m.startswith('selected') else 1/3;setup(s)
                threads=3 if m=='video' else best[s];cv2.setNumThreads(threads)
                out=path/(f"{ride}-{win['block']}-{win['window']}-{m}.json")
                io.write(out,trial(ride,win,m,bank,prior,*dd[ride],threads))
if __name__=='__main__':main()
