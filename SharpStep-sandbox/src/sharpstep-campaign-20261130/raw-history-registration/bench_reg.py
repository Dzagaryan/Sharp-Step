from runtime_reg import *
import json,os,sys
D=Path(__file__).resolve().parent
def run():
    core=int(sys.argv[1]);os.sched_setaffinity(0,{core});cv2.setNumThreads(1);raw.torch.set_num_threads(1)
    net=fx.iv.load_small()['cfa'];post=raw.post_weights();src=B/'cfa-independent';rows=[]
    # Two fixed cuts from separate known VAL routes; inverse order on the second route.
    for route,start,order in [(21,38,['rgb-past','fixed4','sweep']),(29,98,['sweep','fixed4','rgb-past'])]:
        key=f'{route:04d}';c,ts,lab=fx.unpack(src,key,start,50)
        with np.load(src/'motion'/(key+'.npz')) as archive:z={k:archive[k] for k in EXPOSED}
        data=[packed(v) for v in c];assert np.array_equal(unpack(data[0]),c[0])
        ref,_,_=predict(sensor_history(z),c,ts,net,post,order)
        for method in order:
            eng=Stream(method,net)
            # Warm the executable path outside the measured stream, then reset all image history.
            eng.push(data[0],ts[0],z);eng=Stream(method,net)
            frameclock=time.perf_counter()+.01
            for j,(blob,t) in enumerate(zip(data,ts)):
                target=frameclock+(t-ts[0]);left=target-time.perf_counter()
                if left>0:time.sleep(left)
                before=time.process_time();out,parts=eng.push(blob,t,z);end=time.perf_counter();cpu=(time.process_time()-before)*1000
                error=np.abs(out.astype('i2')-ref[method][j]);mx=int(np.max(error))
                assert mx<=1,(method,route,j,mx)
                rows.append(dict(method=method,route=route,frame=j,stages_ms=parts.tolist(),cpu_ms=cpu,total_age_ms=(end-target)*1000,changed_fraction=float(np.mean(error>0)),max_abs=mx))
    raw.wr(D/'replay-rows.json',rows)
    summary={}
    for m in ['rgb-past','fixed4','sweep']:
        rr=[v for v in rows if v['method']==m]
        a=np.array([v['stages_ms'] for v in rr]);ages=np.array([v['total_age_ms'] for v in rr])
        summary[m]=dict(n=len(rr),p50_component_ms=np.median(a,axis=0).tolist(),service_p95_ms=float(np.percentile(a[:,-1],95)),cpu_per_frame_ms=float(np.mean([v['cpu_ms'] for v in rr])),full_arrival_to_rgb_p95_ms=float(np.percentile(ages,95)),within33_fraction=float(np.mean(ages<=1000/30)),max_compatibility_lsb=max(v['max_abs'] for v in rr),mean_changed_fraction=float(np.mean([v['changed_fraction'] for v in rr])))
    raw.wr(D/'replay.json',dict(cpu=core,normal_clock_hz=30,deadline_ms=1000/30,queue='FIFO all captured, no drops',summary=summary))
if __name__=='__main__':run()
