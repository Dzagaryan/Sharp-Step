import json
import cv2,numpy as np,torch
from modules import HERE,ev,geo,ARMS,write
from source_rgb import ride_info
from restored_inputs import sequence,guidance
from physical_network_pnp import follow
from scipy.spatial.transform import Rotation

def main():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    with np.load(HERE/'frames/calibration/0-0.npz') as z:
        im=z['L'][:7];pair=z['R'][3];li=z['l'][:7]
    d,_,rig,r,_=ride_info('calibration');t=d['left_t'][li];w=d['gyro']@rig['axes'][0].T
    bank=ev.weights(841135,ARMS[3:])
    base=sequence(im,t,d['imu_t'],w,r['K'][0],50,8,bank)
    altered=im.copy();altered[4:]=255-altered[4:]
    ww=w.copy();ww[d['imu_t']>t[3]]+=10
    test=sequence(altered,t,d['imu_t'],ww,r['K'][0],50,8,bank)
    errors={k:int(np.max(abs(base[k][:4].astype(int)-test[k][:4].astype(int)))) for k in base}
    assert max(errors.values())==0
    C=np.array([[0,-1,0],[0,0,-1],[1,0,0.]])
    K=np.array([[276,0,191.5],[0,276,107.5],[0,0,1.]])
    ts=np.arange(0,1,.0025)
    wsim=np.column_stack([.2*np.sin(ts*20),.4*np.cos(ts*10),.25*np.sin(ts*17)])
    stamp=.4
    from fusion import measured_rotation,rotation_map,GRID
    R=measured_rotation(ts,wsim,stamp-.008,stamp,stamp)
    original=np.rint(np.clip(128+12*(rotation_map(R)-GRID),0,255)).astype('u1')
    own=guidance(ts,wsim@C.T,stamp,K,8)
    diff=np.abs(original.astype(int)-own.astype(int))
    assert diff.max()<=1 and np.mean(diff!=0)<1e-3
    raw=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in im[3:]]
    Rimg=cv2.cvtColor(pair,cv2.COLOR_RGB2GRAY);source=geo.landmarks(raw[0],Rimg,r)
    a=geo.solve_window(raw,Rimg,r);ids,xy=follow(raw,source[1]);b=geo.pnp(source[0][ids],xy,r['K'][0],r['size'])
    assert a['ok']==b['ok'] and a['tracks']==b['tracks'] and a['orientation']==b['orientation']
    write(HERE/'adaptation-checks.json',dict(component_prefix_max_byte_diff=errors,byte_difference_simulation_max=int(diff.max()),
        byte_difference_simulation_fraction=float(np.mean(diff!=0)),raw_PnP_matches_original=True,
        raw_tracks=b['tracks'],read_three_real_past_frames=True))
if __name__=='__main__':main()
