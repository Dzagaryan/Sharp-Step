"""Change only sensor transport on an additional frozen Go2 turn suite."""
import pickle
import numpy as np
from scipy.spatial.transform import Slerp,Rotation
from calibrated import apply
from experiment import HERE,RUNS,models,metrics,save
from transfer import read,predict,OFF
from collections import defaultdict

def main():
    nets=models()
    with (HERE/'strength.pkl').open('rb') as f:strength=pickle.load(f)
    source=RUNS/'north-star-fast-turn-preview-physics-dev-v1'
    optical=RUNS/'north-star-fast-turn-preview-optics-dev-v1/images'
    weights=np.load(RUNS/'north-star-preview-mechanism-v1/head-preview60.npz')
    rows=[]
    for item in read(source/'design.json')['clips']:
        name=item['clip_id']; folder=source/'physical'/name
        packet=next(e for e in read(folder/'wire.json')['events'] if e['kind']=='observer')
        cmd=packet['packet']; arrival=packet['sim_s']
        with np.load(folder/'physics/trajectory.npz') as z:
            times=z['time_s']; xyz=z['camera_position_m'][0]
            rot=Slerp(times,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
            streams={k:(times[::step],z[src][0,::step],lag) for k,src,step,lag in [('imu','imu',20,.02),('joint','joints',4,.02),('stance','contacts_n',2,.005)]}
        images={k:np.load(optical/name/f'{k}.npy',mmap_mode='r') for k in ['raw20','photon20','sharp']}
        signed=read(RUNS/'north-star-fast-turn-preview-map-transfer-dev-v1/scores'/f'{name}.json')
        for frame in signed['frames']:
            i=frame['frame']; c=frame['center']; lock=frame['cutoff']
            img=images['raw20'][i]; ref=images['sharp'][i]
            ps=np.column_stack([np.interp(c+OFF,times,col) for col in xyz.T])
            center=rot(c)
            tp=np.column_stack([center.inv().apply(ps-ps[2]),(center.inv()*rot(c+OFF)).as_rotvec()])
            def measure(p):
                return metrics(apply(nets['rapid'],strength['rapid'],img,p,True),ref)
            metric={'truth':measure(tp),'raw':metrics(img,ref),'photon':metrics(images['photon20'][i],ref)}
            for factor in [0,1,2]:
                ch={k:(t,t+factor*lag,v) for k,(t,v,lag) in streams.items()}
                h,ok=predict(ch,'S',lock,True); assert ok
                ts,avail,v=ch['imu']
                last=np.searchsorted(avail,lock+1e-12,side='right')-1
                qs=c+np.array([-.240,-.160,-.120,-.080,-.040,-.020,0.,.010])
                active=(arrival<=lock+1e-12)&(qs>=cmd['apply_sim_s']-1e-12)&(qs<cmd['end_sim_s']-1e-12)
                delta=active*(cmd['yaw_rad_s']-float(v[last,2]))
                hp=h+((delta/weights['scale'])@weights['weights']).reshape(5,6)
                metric[f'H{factor}']=measure(h); metric[f'HP{factor}']=measure(hp)
            rows.append(dict(route=item['family'],clip=name,frame=i,early=frame['before_sensor'],metrics=metric))
    assert len(rows)==108
    save('transport-frames.json',rows)
if __name__=='__main__':main()
