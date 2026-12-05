"""Frozen inference sees observations only. Evaluation opens the separate label file afterwards."""
from validate import *
from analysis import aggregate
CONFIRM=PARENT/'confirm'
def route(i):
    os.sched_setaffinity(0,{(2,4,6,7)[i]});cv2.setNumThreads(1);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    api=BurstScorer(1);arms=('raw','rgb','raw_on_rgb','base')
    for s in read(CONFIRM/'design.json')['clips'][i::4]:
        tag=s['clip_id']
        for start in (38,98):
            src=CONFIRM/'images'/tag/(str(start)+'.npz');out=HERE/'confirm-scores'/tag/(str(start)+'.json')
            if out.exists():continue
            groups={}
            with np.load(src) as f:
                raw_values={l:f[f'raw_{l}'] for l,ms in LEVELS}
                assert set(f.files)=={'centers',*(f'raw_{l}' for l,ms in LEVELS)}
            preds={l:api.predict_sequence(raw_values[l],l,ms,arms) for l,ms in LEVELS}
            with np.load(CONFIRM/'labels'/tag/(str(start)+'.npz')) as f:gt=f['sharp'];truth=f['truth'];n=int(f['n_all'])
            for l,ms in LEVELS:
                scores={}
                for arm,v in preds[l].items():
                    val=ev.photo_metrics(v,gt);err=(v.astype('f4')-gt)**2;frame=10*np.log10(255**2/err.mean((1,2,3)))
                    val.update(sse=float(err.sum(dtype='f8')),N=int(err.size),frame_psnr=frame.tolist(),site_sse=float((err*MASK[None]).sum(dtype='f8')),missing_sse=float((err*(1-MASK)[None]).sum(dtype='f8')),tracks=ev.previous.measure_trajectories([cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in v],truth,n));scores[arm]=val
                groups[l]=scores
            write(out,dict(route=tag,start=start,n=n,results=groups));print(tag,start,flush=True)
def main():
    if not (CONFIRM/'open-test.json').exists():raise RuntimeError('The common new cohort has not been opened.')
    if not (HERE/'validation.json').exists():raise RuntimeError('Finish old validation before the held cohort.')
    ids=[v['clip_id'] for v in read(CONFIRM/'design.json')['clips']];assert len(ids)==45
    with ProcessPoolExecutor(4) as q:list(q.map(route,range(4)))
    res=aggregate(HERE/'confirm-scores',ids);write(HERE/'confirm-results.json',res)
if __name__=='__main__':main()
