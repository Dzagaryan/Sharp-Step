from windows import *
from search import lk
from time import perf_counter
def capture():
    os.sched_setaffinity(0,{20});cv2.setNumThreads(1)
    ws=[w for w in read(HERE/'design.json')['windows'] if w['split']=='test']
    ids=np.unique(np.concatenate([w['j']+np.arange(6) for w in ws]))
    arr=[np.load(root/'frames/left.npy',mmap_mode='r') for root in (HERE,BASE)]
    bankid=[np.load(root/'frames/left-ids.npy') for root in (HERE,BASE)]
    missing=np.setdiff1d(ids,np.concatenate(bankid));_,rig=rigdata();shape=rig['size'][::-1];folder=HERE/'native';folder.mkdir(exist_ok=True)
    mmap=np.lib.format.open_memmap(folder/'left.npy',mode='w+',dtype='u1',shape=(len(ids),*shape))
    for a,key in zip(arr,bankid):
        common=np.intersect1d(ids,key);mmap[np.searchsorted(ids,common)]=a[np.searchsorted(key,common)]
    start=max(0,int(missing[0]//100)-1);dest=set(missing);stop=int(missing[-1])+1
    cmd=['ffmpeg','-nostdin','-v','error','-threads','2','-ss',str(start),'-i',str(C/'short/img_left.mp4'),'-filter_threads','1','-vf',f'scale={shape[1]}:{shape[0]}','-frames:v',str(stop-start*100),'-fps_mode','passthrough','-pix_fmt','gray','-f','rawvideo','pipe:1']
    check=set(np.intersect1d(ids,bankid[0])[::70]);count=0
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        for i in range(start*100,stop):
            v=proc.stdout.read(shape[0]*shape[1]);assert len(v)==np.prod(shape)
            if i in dest or i in check:
                x=cv2.remap(np.frombuffer(v,'u1').reshape(shape),*rig['maps'][0],cv2.INTER_LINEAR);ix=np.searchsorted(ids,i)
                if i in check:assert np.array_equal(mmap[ix],x);count+=1
                if i in dest:mmap[ix]=x
        assert proc.wait()==0
    mmap.flush();np.save(folder/'left-ids.npy',ids);write(folder/'identity.json',dict(frames=len(ids),reused=len(ids)-len(missing),new=len(missing),byte_identity_checks=count))
def chain(imgs,uv):
    good=np.ones(len(uv),bool);xy=uv.copy();lat=[]
    for a,b in zip(imgs,imgs[1:]):
        t0=perf_counter();idx=np.flatnonzero(good);ans,keep=lk(a,b,xy[idx]);xy[idx]=ans;good[idx]=keep>0;lat.append((perf_counter()-t0)*1000)
    return xy,good.astype('f4'),lat
def run():
    sys.path.insert(0,str(HERE))
    from aggregate import intervals
    from search import metrics
    assert (HERE/'FROZEN.json').is_file();os.sched_setaffinity(0,{22});cv2.setNumThreads(1)
    ws=[w for w in read(HERE/'design.json')['windows'] if w['split']=='test'];folder=HERE/'native';ids=np.load(folder/'left-ids.npy');imgs=np.load(folder/'left.npy',mmap_mode='r')
    allm=[];late=[];b=[];steps=[];raw=np.zeros(4,int);output=folder/'traces';output.mkdir(exist_ok=True)
    for w in ws:
        j=w['j'];im=imgs[np.searchsorted(ids,j+np.arange(6))]
        with np.load(HERE/'records/test'/f'{j}.npz') as z:
            p=z['uv'];i=z['ids'];y=z['observed']
            xy,sc,tms=chain(im,p);out=metrics(xy,sc,.5,i,y);allm.append(out);steps.append(tms);b.append(w['block'])
            new=np.linalg.norm(xy[i]-y,axis=1)<=2.5;known=sc[i]>.5
            raw+=[np.sum(known&new),np.sum(known&~new),np.sum(~known),len(p)-len(i)]
            np.savez_compressed(output/f'{j}.npz',xy=xy,accepted=sc)
    m=np.array(allm);tt=np.array(steps);bo=np.array(b);diag={}
    for name,val in [('final_link_ms',tt[:,-1]),('sum_five_ms',tt.sum(1)),('all_links',tt.ravel())]:diag[name]=np.quantile(val,[.5,.95]).tolist()
    write(folder/'result.json',dict(absolute={k:intervals(m[:,a],bo) for a,k in enumerate(['correct','false','reject','all_issued','unknown_issued'])},raw_counts=raw.tolist(),timing_p50_p95=diag,individual_link_over_10ms=int(np.sum(tt>10)),n_links=int(tt.size),windows=len(ws)))
if __name__=='__main__':capture() if sys.argv[1]=='capture' else run()
