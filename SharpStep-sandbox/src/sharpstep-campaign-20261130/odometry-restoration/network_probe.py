from restore import *
import importlib.util
import torch
from concurrent.futures import ProcessPoolExecutor
module=importlib.util.spec_from_file_location('trained_video_restore',BASE/'temporal-network/evaluate.py')
nn=importlib.util.module_from_spec(module);sys.path.insert(0,str(BASE/'temporal-network'));module.loader.exec_module(nn)
def lane(i):
    bind(i);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    cfg=read(HERE/'fk.json');param=np.array(cfg['params']);th=cfg['threshold_n'];depfix=read(HERE/'selected.json')['depth_m']
    bank=nn.weights(841135,['motion'])
    for spec in specs()[30:45][i::4]:
        key=spec['clip_id']
        with np.load(SRC/'motion'/(key+'.npz')) as z:
            od,_,_=streams(z,param,th);sensors=reference.sensors(z)
        for start in (38,98):
            for l,ms in LIGHTS:
                out=HERE/'network'/key/f'{start}-{l}.json'
                if out.exists():continue
                with np.load(SRC/'images'/key/f'{start}.npz') as left,np.load(HERE/'data'/key/f'{start}.npz') as r:
                    field=f'raw_{l}_{ms}';raw=left[field][-12:];ts=left['centers'][1:];sharp=left['sharp'][1:]
                    truth=left['truth'];n=int(left['n_all']);right=photo(r[field],l,ms)
                    ref=(r['reference_camera_xyz'],r['reference_camera_rot']);depth=r['depth']
                est=od.poses(ts);x=nn.sequence(raw,*sensors,ts,l,ms)
                photons=list(x[:,:,:,3:6].copy());g=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in photons]
                sd=[stereo(a,b,depfix)[0] for a,b in zip(photons,right)]
                def oracle(j,k):
                    m,z=project(ref,j,k,depth[j],True)
                    return m,visible(m,z,depth[k]).astype('f4')
                rows={}
                for mode in ('dis','gyro_dis','stereo_dis','oracle_visible'):
                    if mode!='dis':
                        def mapping(j,k):
                            if mode=='oracle_visible':return oracle(j,k)[0]
                            m=project(est,j,k,sd[j] if mode=='stereo_dis' else depfix,rotate_only=mode=='gyro_dis')
                            return dis(g[j],g[k],m)
                        history=produce(photons,l*ms/8,mapping,oracle if mode=='oracle_visible' else None)[0]
                        x[:,:,:,6:9]=np.array(history)
                    pred=nn.output(bank,x,l,ms)['motion']
                    metrics=metric(pred,sharp,depth)
                    if mode=='dis':
                        old=read(BASE/'temporal-network/evaluation/val/841135'/key/f'{l}.json')['windows'][str(start)][f'{ms}-motion']['rgb']['db']
                        np.testing.assert_allclose(metrics[:2],old,atol=.0002,rtol=0)
                    rows[mode]=dict(rgb=metrics,tracks=measure_trajectories([cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in pred],truth,n))
                write(out,rows)
        print(key,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
