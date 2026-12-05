from mechanism import *
from lidar_clock_audit import low_pose
def low_lane(i):
    bind(i);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    bank=nn.weights(841135,['motion']);prior=read(P/'prior.json');d,rig=info('short')
    with h5py.File(CACHE/'short/data.h5') as f:world=low_pose(f,rig)
    for w in read(P/'design.json')['short'][i::2]:one(w,d,rig,bank,prior,world,P/'mechanism-low')
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(low_lane,range(2)))
