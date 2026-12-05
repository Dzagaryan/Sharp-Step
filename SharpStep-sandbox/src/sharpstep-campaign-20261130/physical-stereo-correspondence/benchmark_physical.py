"""Time a single selected physical frontend from already rectified decoded sensor pixels."""
import os,time,platform
import cv2,numpy as np
from physical_vo import HERE,read,write,rig,data,banks,six,track,combine

def timing(seq,right,cal,name):
    stamp=time.perf_counter_ns;start=stamp();x,u=banks(seq[0],right[0],cal,name);t0=stamp();updates=[(t0-start)/1e6];mid=5
    h,_=track(seq[:mid+1],u,'lk');t1=stamp();fit=lambda xyz,obs:six(xyz[obs[1]],obs[0][obs[1]],cal);a=fit(x,h[-1]);y,v=banks(seq[mid],right[1],cal,name);t2=stamp()
    m,_=track(seq[mid:],v,'lk');b=fit(y,m[-1]);ch=combine(a,b)
    if not ch['ok']:
        h,_=track(seq,u,'lk');ch=fit(x,h[-1])
    end=stamp();return ch,[(end-start)/1e6,(t2-t1)/1e6,updates[0]]

def main():
    cv2.setNumThreads(1);os.sched_setaffinity(0,{10});cal=rig(data('long'));windows=read(HERE/'design.json')['long']['windows'];entries=windows[::4];log=[]
    names=['orb','global_all','grid'];sample={n:[] for n in names}
    for i,w in enumerate([entries[0]]+entries):
        with np.load(HERE/'images/long'/(w['id']+'.npz')) as z:left=z['left'];right=z['right']
        prior=read(HERE/'records/long'/(w['id']+'.json'))['methods']
        for j in range(3):
            name=names[(i+j)%3];p,ms=timing(left,right,cal,name);ref=prior[name]['est']['chain'];assert p['ok']==ref['ok']
            if p['ok']:
                for k in ['translation','orientation']:np.testing.assert_allclose(p[k],ref[k],rtol=0,atol=1e-10)
            if i:sample[name].append(ms);log.append(dict(window=w['id'],method=name,total_initial_and_middle_ms=ms))
    write(HERE/'timing.json',dict(cpu=next(l.split(':')[-1].strip() for l in open('/proc/cpuinfo') if 'model name' in l),cores=[10],threads=1,opencv=cv2.__version__,
       n_each=len(entries),clock='perf_counter_ns, single warmed offline per 12 exposure window, excludes HEVC decoding/remap; verification repeats RANSAC to extract position',
       columns=['total_ms','midpoint_pose_and_new_stereo_ms','first_stereo_ms'],p50_p95={n:np.quantile(x,[.5,.95],axis=0).tolist() for n,x in sample.items()},rows=log))
if __name__=='__main__':main()
