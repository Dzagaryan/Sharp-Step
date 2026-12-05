from samples import *
from fast_simple import Detail
from time import perf_counter_ns
@torch.inference_mode()
def go(light=1000,ms=8):
    # Chronological CPU-only images. Random noise generation, file decoding and scoring do not enter durations.
    os.sched_setaffinity(0,{2,4,6});imgs=[]
    for key in ('0001','0012','0023','0030'):
        with np.load(SRC/'images'/key/'38.npz') as z:imgs.append(np.stack([mosaic(v) for v in z[f'raw_{light}_{ms}'][-12:]]))
    from platform import processor
    from datetime import datetime, timezone
    metadata={'started_utc':datetime.now(timezone.utc).isoformat(),'cpu_affinity':sorted(os.sched_getaffinity(0)), 'host_start_load_1_5_15':os.getloadavg(),'input':f'{light}e / {ms} ms; 384x216; four old training worlds', 'governor':Path('/sys/devices/system/cpu/cpu2/cpufreq/scaling_governor').read_text().strip(),'cpu':[t.strip() for t in Path('/proc/cpuinfo').read_text().splitlines() if t.startswith('model name')][0].split(':')[-1].strip(),'torch':str(torch.__version__),'opencv':str(cv2.__version__)}
    result={};levels=torch.tensor([[light,ms]],dtype=torch.float32)
    for th in (1,2,3):
        for arm in ('base_only','base_refit','detail_planes','rgb','raw'):
            api=BurstScorer(th);api.predict_sequence(imgs[0][:3],light,ms,(arm if arm in ('rgb','raw') else 'base',));vals=[];prep=[]
            if arm=='base_refit':
                head=Residual().eval().to(memory_format=torch.channels_last);head.load_state_dict(torch.load(HERE/'models/base_refit.pt',weights_only=True,map_location='cpu'))
            started=[]
            original=api.inputs.update
            def wrapped(*args):
                t=perf_counter_ns();ans=original(*args);started.append((perf_counter_ns()-t)/1e6);return ans
            api.inputs.update=wrapped
            for j,x in enumerate(imgs):
                api.reset();history=History();simple=Detail()
                for k,v in enumerate(x):
                    tic=perf_counter_ns()
                    if arm in ('base_only','base_refit'):
                        _,rawm,guide=primary(v,light,ms);h=history.update(guide,light*ms/8);im=base_output(api.inputs.model,np.concatenate((rawm,guide,h),2),light,ms)
                        if arm=='base_refit':
                            info=np.zeros((*v.shape,28),'u1');info[:,:,:7]=np.concatenate((im,v[...,None],rawm),2)
                            the=torch.from_numpy(info[None]).permute(0,3,1,2).float().contiguous(memory_format=torch.channels_last);im=head(the,levels)[0].mul(255).round().clamp(0,255).byte().permute(1,2,0).contiguous().numpy()
                    elif arm=='detail_planes':im=simple.update(v,light,ms)
                    else:im=api.update(v,light,ms,(arm,))[arm]
                    elapsed=(perf_counter_ns()-tic)/1e6
                    if k>=3:
                        vals.append(elapsed)
                        if arm in ('raw','rgb'):prep.append(started[-1])
            result[f'{th}-{arm}']=dict(duration_ms=np.quantile(vals,[.5,.95,1]).tolist(),n=len(vals),in_33ms=int((np.array(vals)<=100/3).sum()),prep_ms=np.quantile(prep,[.5,.95]).tolist() if prep else None, duration_each_ms=vals, input_prep_each_ms=prep)
    suffix='' if light==1000 else f'-{light}'
    write(HERE/f'timing{suffix}.json',result)
    metadata['finished_utc']=datetime.now(timezone.utc).isoformat();metadata['host_end_load_1_5_15']=os.getloadavg();write(HERE/f'timing-environment{suffix}.json',metadata)
if __name__=='__main__':
    if len(sys.argv)>1:go(int(sys.argv[1]),int(sys.argv[2]))
    else:go()
