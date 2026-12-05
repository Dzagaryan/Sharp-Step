"""Frozen post-ISP photometric arms on actual decoded RGB. Save grayscale only after applying the color operator."""
from io_vo import *
from concurrent.futures import ProcessPoolExecutor
import argparse,hashlib
def lane(job):
    ride,a,b,side,begin,end,core=job;os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(B.parent/'sharpstep-campaign-20261128/photon-first'))
    from noisy_rgb import NoisyRGBRestorer,cal,ex,mix
    model=NoisyRGBRestorer();folder=D/'images'/label(ride,a,b);src=np.load(folder/(side+'.npy'),mmap_mode='r')
    paths={k:folder/(k+'-'+side+'.tmp.npy') for k in ('clahe','photon','first_blind')};out={k:np.lib.format.open_memmap(p,mode='r+') for k,p in paths.items()}
    contrast=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8));stats=[]
    with torch.inference_mode():
        for i in range(begin,end):
            rgb=src[i];start=time.perf_counter();g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);out['clahe'][i]=contrast.apply(g)
            t1=time.perf_counter();ph=cal.base_rgb(rgb,True);t2=time.perf_counter();fr=mix(ph,ex.restore(model.net,ph,model.zero,.02),.5)
            if i==begin:np.testing.assert_array_equal(fr,model(rgb))
            out['photon'][i]=cv2.cvtColor(ph,cv2.COLOR_RGB2GRAY);out['first_blind'][i]=cv2.cvtColor(fr,cv2.COLOR_RGB2GRAY)
            stats.append([1000*(t1-start),1000*(t2-t1),1000*(time.perf_counter()-t2)])
    for dest in out.values():dest.flush()
    return dict(side=side,lo=begin,hi=end,ms=np.median(stats,axis=0).tolist())
def main():
    v=argparse.ArgumentParser();v.add_argument('ride');v.add_argument('a',type=int);v.add_argument('b',type=int);v.add_argument('cores',type=int,nargs='+');arg=v.parse_args()
    folder=D/'images'/label(arg.ride,arg.a,arg.b)
    while not all((folder/(s+'.npy')).is_file() for s in ('left','right')):time.sleep(1)
    if all((folder/(k+'-'+sd+'.npy')).is_file() for k in ('clahe','photon','first_blind') for sd in ('left','right')):return
    n=len(read(folder/'schedule.json')['times']);jobs=[]
    for sd in ('left','right'):
        for k in ('clahe','photon','first_blind'):
            np.lib.format.open_memmap(folder/(k+'-'+sd+'.tmp.npy'),mode='w+',dtype='u1',shape=(n,364,480))
        boundaries=np.linspace(0,n,max(1,len(arg.cores)//2)+1,dtype=int)
        for start,end in zip(boundaries,boundaries[1:]):jobs.append((arg.ride,arg.a,arg.b,sd,int(start),int(end),arg.cores[len(jobs)%len(arg.cores)]))
    with ProcessPoolExecutor(len(jobs)) as p:result=list(p.map(lane,jobs))
    for sd in ('left','right'):
        for k in ('clahe','photon','first_blind'):(folder/(k+'-'+sd+'.tmp.npy')).replace(folder/(k+'-'+sd+'.npy'))
    write(folder/'post-times.json',dict(lanes=result,weights_sha256=hashlib.sha256((B.parent/'sharpstep-campaign-20261128/photon-first/first_blind.pt').read_bytes()).hexdigest()))
if __name__=='__main__':main()
