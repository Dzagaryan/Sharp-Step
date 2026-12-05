"""Post-hoc timing breakdown of the original shared point selector, extra geometry and final heads."""
import benchmark as bm
from benchmark import *
def main():
    os.sched_setaffinity(0,{22});cv2.setNumThreads(1)
    ws={w['j']:w for w in read(HERE/'design.json')['windows']};runs=read(HERE/'timing.json')['windows'];d,_=source_data();_,rig=rigdata();arch=archive();engine=models()[0];tms=[];errmax=0
    for jj in [runs[0]]+runs:
        w=ws[jj['j']];im=images(w,arch);prev=stereo(im[1],rig)
        t0=perf_counter();now=stereo(im[2],rig);ids,donors=choose(now);uv=now['x'][ids].astype('f8');X=np.array([now['xyz'][i] for i in ids],'f8').reshape(-1,3)
        t1=perf_counter();motion=rigid(now,prev,cycle(now,prev),donors,rig['K'][0]);last,ok=backward(im[2][0],im[1][0],uv);t2=perf_counter()
        p=dict(uv=uv,xyz=X,probes=ids,old=last,good=ok,motion=motion)
        a=one(p,w,rig,d,engine,'base_current');t3=perf_counter()
        with np.load(HERE/'records/test'/f"{w['j']}.npz") as z:
            if len(a):errmax=max(errmax,float(abs(a-z['init_base_current']).max()))
        tms.append(np.diff([t0,t1,t2,t3])*1000)
    a=np.stack(tms[1:]);assert errmax<2e-6
    cols=['common_current_stereo_points','extra_past_stereo_motion_and_lk','one_forecast_head']
    out={k:np.quantile(v,[.5,.95]).tolist() for k,v in zip(cols,a.T)}
    out['total']=np.quantile(a.sum(1),[.5,.95]).tolist();out['given_shared_current_stereo']=np.quantile(a[:,1:].sum(1),[.5,.95]).tolist();out['n']=len(a);out['hostload']=os.getloadavg();out['max_discrepancy']=errmax
    write(HERE/'stages.json',out)
if __name__=='__main__':main()
