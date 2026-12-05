from confirm_score import *
from cfa import stream,mhc,filter_planes
@torch.inference_mode()
def predict(raw,l,ms,core,refit):
    raw=sensor8(raw);hist=History();model_input=[];guides=[]
    for a in raw:
        _,direct,guide=primary(a,l,ms);base=base_output(core,np.concatenate((direct,guide,hist.update(guide,l*ms/8)),2),l,ms)
        info=np.zeros((*a.shape,28),'u1');info[:,:,:7]=np.concatenate((base,a[...,None],direct),2);model_input.append(info);guides.append(guide)
    x=torch.from_numpy(np.stack(model_input)).permute(0,3,1,2).float().contiguous(memory_format=torch.channels_last)
    level=torch.tensor([[l,ms]],dtype=torch.float32)
    pred=torch.cat([refit(tile,level.expand(len(tile),2)) for tile in x.split(3)]).mul(255).round().clamp(0,255).byte().permute(0,2,3,1).contiguous().numpy()
    classic=ev.build(guides,l*ms/8);simple=np.stack([ev.previous.restore_color(a) for a in classic['four_detail']])
    return {'base_refit':pred,'detail_planes':simple}
def score_all(i):
    os.sched_setaffinity(0,{(2,4,6,7)[i]});cv2.setNumThreads(1);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    core=frozen_base();refit=Residual().eval().to(memory_format=torch.channels_last)
    refit.load_state_dict(torch.load(HERE/'models/base_refit.pt',weights_only=True,map_location='cpu'))
    for split in ('val','new'):
        if split=='new':
            assert (CONFIRM/'open-test.json').exists()
            while len(list((CONFIRM/'images').glob('*/complete.json')))<45:time.sleep(.4)
            keys=[v['clip_id'] for v in read(CONFIRM/'design.json')['clips']]
        else:keys=[v['clip_id'] for v in read(SRC/'design.json')['clips'][30:]]
        for k in keys[i::4]:
            for st in (38,98):
                dest=HERE/'additional'/('new-after-capture' if split=='new' else split)/k/(str(st)+'.json')
                if dest.exists():continue
                with np.load((CONFIRM if split=='new' else SRC)/'images'/k/(str(st)+'.npz')) as file:
                    inputs={l:file[f'raw_{l}'] if split=='new' else np.stack([mosaic(v) for v in file[f'raw_{l}_{ms}'][-12:]]) for l,ms in LEVELS}
                outputs={l:predict(inputs[l],l,ms,core,refit) for l,ms in LEVELS}
                with np.load((CONFIRM/'labels' if split=='new' else SRC/'images')/k/(str(st)+'.npz')) as file:
                    gt=file['sharp'][-12:];truth=file['truth'];n=int(file['n_all'])
                by={}
                for l,ms in LEVELS:
                    arm={}
                    for m,v in outputs[l].items():
                        q=ev.photo_metrics(v,gt);err=(v.astype('f4')-gt)**2;frame=10*np.log10(255**2/err.mean((1,2,3)))
                        q.update(sse=float(err.sum(dtype='f8')),N=int(err.size),frame_psnr=frame.tolist(),site_sse=float((err*MASK[None]).sum(dtype='f8')),missing_sse=float((err*(1-MASK)[None]).sum(dtype='f8')),tracks=ev.previous.measure_trajectories([cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in v],truth,n));arm[m]=q
                        if split=='val' and m=='detail_planes':
                            old=read(BASE/'cfa-restoration'/'scores'/'val'/'classical'/k/(str(st)+'.json'))['results'][str(l)][m]
                            assert abs(q['rgb']['db'][0]-old['rgb']['db'][0])<.0005
                    by[l]=arm
                write(dest,dict(route=k,start=st,results=by));print(split,k,st,flush=True)
def main():
    while not (HERE/'models/base_refit.json').is_file():time.sleep(.4)
    assert read(HERE/'models/base_refit.json')['source_order_sha256']==read(HERE/'models/raw.json')['source_order_sha256']
    h=hashlib.sha256((HERE/'models/base_refit.pt').read_bytes()).hexdigest()
    if not (HERE/'additional-frozen.json').exists():write(HERE/'additional-frozen.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),model_sha256=h,refit_features='old baseline + current raw and MHC only',simple='frozen detail_planes',extra_protocol_sha256=hashlib.sha256((HERE/'ADDITIONAL-CONTROLS.md').read_bytes()).hexdigest()))
    with ProcessPoolExecutor(4) as q:list(q.map(score_all,range(4)))
if __name__=='__main__':main()
