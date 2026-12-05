from network_probe import *
from clock_fit import shifts,causal_pose
from fusion import rotation_map
def clock_lane(i):
    bind(i);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    cfg=read(HERE/'fk.json');param=np.array(cfg['params']);th=cfg['threshold_n'];depfix=read(HERE/'selected.json')['depth_m']
    c=read(HERE/'clock-selection.json')
    bank=nn.weights(841135,['motion'])
    for spec in specs()[30:45][i::4]:
        key=spec['clip_id']
        with np.load(SRC/'motion'/(key+'.npz')) as z:
            od,leftstate=shifts(z,param,th,c['alpha'],c['beta']);sensors=reference.sensors(z)
        for start in (38,98):
            for l,ms in (LIGHTS[0],LIGHTS[2]):
                out=HERE/'clock-network'/key/f'{start}-{l}.json'
                if out.exists():continue
                with np.load(SRC/'images'/key/f'{start}.npz') as left,np.load(HERE/'data'/key/f'{start}.npz') as right:
                    field=f'raw_{l}_{ms}';raw=left[field][-12:];ts=left['centers'][1:];sharp=left['sharp'][1:]
                    truth=left['truth'];n=int(left['n_all']);right_photo=photo(right[field],l,ms);depth=right['depth']
                close=ts+ms/2000
                est=causal_pose(od,leftstate,ts,close)
                x=nn.sequence(raw,*sensors,ts,l,ms)
                _,ra=causal_pose(od,leftstate,ts-ms/2000,close)
                _,rb=causal_pose(od,leftstate,close,close)
                for j,mat in enumerate(ra.swapaxes(1,2)@rb):
                    x[j,:,:,9:11]=np.rint(np.clip(128.+12.*(rotation_map(mat)-GRID),0.,255.)).astype('u1')
                photons=list(x[:,:,:,3:6].copy());g=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in photons]
                sd=[stereo(a,b,depfix)[0] for a,b in zip(photons,right_photo)]
                rows={}
                for mode in ('clock_plain','clock_gyro_dis','clock_fixed_dis','clock_stereo_dis'):
                    if mode!='clock_plain':
                        def mapping(j,k):
                            d=sd[j] if mode=='clock_stereo_dis' else depfix
                            return dis(g[j],g[k],project(est,j,k,d,rotate_only=mode=='clock_gyro_dis'))
                        history=produce(photons,l*ms/8,mapping)[0]
                        x[:,:,:,6:9]=np.array(history)
                    pred=nn.output(bank,x,l,ms)['motion']
                    rows[mode]=dict(rgb=metric(pred,sharp,depth),classic=metric(x[:,:,:,6:9],sharp,depth),
                        tracks=measure_trajectories([cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in pred],truth,n))
                write(out,rows)
        print(key,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(clock_lane,range(4)))
