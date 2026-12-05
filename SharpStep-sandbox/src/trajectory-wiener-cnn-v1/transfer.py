"""Frozen transfer to 54 early noisy GS20 captures with real, time-gated plan packets."""
import hashlib
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from experiment import RUNS, models, restore, metrics, save

BASE = RUNS/'north-star-preview-shape-confirm-v1'
sys.path.insert(0,str(RUNS/'north-star-window-command-live-v1'))
from input_features import predict, OFF

def digest(v):
    return hashlib.sha256(np.ascontiguousarray(v)).hexdigest()

def read(p):
    return json.loads(p.read_text())

def records():
    with np.load(RUNS/'north-star-preview-mechanism-v1/head-preview60.npz') as z:
        weights,scale=z['weights'],z['scale']
    for file in sorted((BASE/'images').glob('*.npz')):
        clip=file.stem
        directory=BASE/'physical'/clip
        score=read(BASE/'scores'/f'{clip}.json')
        with np.load(directory/'physics/trajectory.npz') as z:
            times=z['time_s']
            positions=z['camera_position_m'][0]
            rot=Slerp(times,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
            channels={}
            for key,src,stride,lag in [('imu','imu',20,.020),('joint','joints',4,.020),('stance','contacts_n',2,.005)]:
                channels[key]=(times[::stride], times[::stride]+lag, z[src][0,::stride])
        pkt=next(e for e in read(directory/'wire.json')['events'] if e['kind']=='observer')
        packet=json.loads(bytes.fromhex(pkt['hex']))
        with np.load(file) as bank:
            for row in score['rows']:
                f=row['frame']; center=row['center']; cutoff=row['lock']
                at=center+OFF
                p=np.column_stack([np.interp(at,times,col) for col in positions.T])
                reference=rot(center)
                truth=np.column_stack([reference.inv().apply(p-p[2]),(reference.inv()*rot(at)).as_rotvec()])
                sensor,valid=predict(channels,'S',cutoff,True)
                assert valid and digest(sensor)==row['forecast_sha']['H']
                obs_t,arrival,values=channels['imu']
                last=np.searchsorted(arrival,cutoff+1e-12,side='right')-1
                query=center+np.array([-.240,-.160,-.120,-.080,-.040,-.020,0.,.010])
                active=(query>=packet['apply_sim_s']-1e-12)&(query<packet['end_sim_s']-1e-12)
                innovation=(pkt['sim_s']<=cutoff+1e-12)*active*(float(packet['yaw_rad_s'])-float(values[last,2]))
                command=sensor+((innovation/scale)@weights).reshape(5,6)
                assert digest(command)==row['forecast_sha']['HP']
                img=bank[f'raw_{f}_20']; target=bank[f'sharp_{f}']
                yield score['family'],clip,f,bool(np.any(innovation)),img,target,truth,sensor,command,bank[f'photon_{f}_20'],bank[f'truth_{f}_20']

def cases():
    return {(clip,f):(img,target,truth,sensor,command) for _,clip,f,_,img,target,truth,sensor,command,_,_ in records()}

def evaluate():
    nets=models()
    data=[]
    for family,clip,f,changed,img,target,truth,sensor,command,photon,old in records():
        output={'raw':img,'photon':photon,'previous_truth':old}
        for name,path in [('uniform',truth),('rapid',truth),('blind',0*truth),('zero',0*truth),('sensor',sensor),('command_sensor',command)]:
            output[name]=restore(nets.get(name,nets['rapid']),img,path,1/np.sqrt(2500))
        data.append(dict(route=family,clip=clip,frame=f,changed=changed,metrics={k:metrics(v,target) for k,v in output.items()}))
    assert len(data)==54
    save('noisy-frames.json',data)

if __name__=='__main__':
    evaluate()
