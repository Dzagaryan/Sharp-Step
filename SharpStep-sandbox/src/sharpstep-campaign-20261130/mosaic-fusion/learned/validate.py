from samples import *
import evaluate_bank as ev
def validate(i):
    os.sched_setaffinity(0,{(2,4,6,7)[i]});cv2.setNumThreads(1);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    scorer=BurstScorer(threads=1);methods=('raw','rgb','raw_on_rgb','rgb_on_raw','base','raw_no_history','rgb_no_history')
    for spec in read(SRC/'design.json')['clips'][30:][i::4]:
        key=spec['clip_id'];root=SRC/'images'/key
        for start in read(root/'complete.json')['windows']:
            out=HERE/'val'/key/(str(start)+'.json')
            if out.exists():continue
            groups={};coverage={}
            with np.load(root/(str(start)+'.npz')) as file:
                gt=file['sharp'][-12:];truth=file['truth'];n=int(file['n_all'])
                for l,ms in LEVELS:
                    trackm=('raw','rgb','raw_on_rgb','base');raw=np.stack([mosaic(v) for v in file[f'raw_{l}_{ms}'][-12:]])
                    p=scorer.predict_sequence(raw,l,ms,methods);tab={}
                    for tag,v in p.items():
                        metrics=ev.photo_metrics(v,gt);err=(v.astype('f4')-gt)**2
                        frame_mse=err.mean((1,2,3));db=10*np.log10(255**2/frame_mse)
                        metrics.update(sse=float(err.sum(dtype='f8')),N=int(err.size),frame_psnr=db.tolist(),site_sse=float((err*MASK[None]).sum(dtype='f8')),missing_sse=float((err*(1-MASK)[None]).sum(dtype='f8')))
                        if tag in trackm:metrics['tracks']=ev.previous.measure_trajectories([cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in v],truth,n)
                        tab[tag]=metrics
                    old=read(BASE/'cfa-restoration'/'scores'/'val'/'small'/key/(str(start)+'.json'))['results'][str(l)]['cfa']
                    assert abs(old['rgb']['db'][0]-tab['base']['rgb']['db'][0])<.001
                    groups[l]=tab
            write(out,dict(route=key,start=start,results=groups));print(key,start,flush=True)
def freeze():
    a,b=[read(HERE/'models'/(k+'.json')) for k in ('raw','rgb')]
    assert a['params']==b['params'] and a['source_order_sha256']==b['source_order_sha256']
    files=[HERE/'models'/f'{k}{ext}' for k in ('raw','rgb') for ext in ('.pt','.json')]+[HERE/'scorer.py',HERE/'samples.py',HERE/'train.py',HERE/'PROTOCOL.md',BASE/'cfa-restoration/weights/cfa/step-4000.pt',PARENT/'fuse.py']
    out={str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    write(HERE/'FROZEN.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),models=out,order_sha256=a['source_order_sha256'],train=30,validation=15,indicator='1000/8 full delta raw-base and raw-rgb; all arms final 4000 steps before optical VALIDATION scores'))
if __name__=='__main__':
    while not all((HERE/'models'/(k+'.json')).exists() for k in ('raw','rgb')):time.sleep(1)
    freeze()
    with ProcessPoolExecutor(4) as q:list(q.map(validate,range(4)))
