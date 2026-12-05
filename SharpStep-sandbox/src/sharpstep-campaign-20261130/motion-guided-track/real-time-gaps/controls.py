from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
from assay import rotate
from source import H,ROOT,load,calibration,CACHE,write
from octosense_read import read_protocol
def main():
    checks={}
    pinned=read_protocol()
    for ride,part in [('calibration','short'),('holdout','long')]:
        data,_,_=load(ride);rig=calibration(data,ride)
        sha={}
        for s in ('left','right'):
            with (CACHE/part/f'img_{s}.mp4').open('rb') as fp:
                got=hashlib.file_digest(fp,'sha256').hexdigest()
            assert got==pinned[ride]['img_'+s+'_sha256'];sha[s]=got
        times=data['left_t'][1000:1003]
        x=np.array([[93.,89.],[128.,81.],[355.,248.]])
        y=rotate(x,times[1],times[2],data,rig)
        changed=data.copy();changed['gyro']=data['gyro'].copy()
        changed['gyro'][data['imu_t']>times[2]]=-23450.
        np.testing.assert_array_equal(y,rotate(x,times[1],times[2],changed,rig))
        R=Rotation.from_rotvec([0.,.04,0.])
        synth={'imu_t':np.linspace(0,.04,17),'gyro':np.tile([0.,1.,0.],(17,1))}
        k=rig['K'][0];fake=dict(K=[k],axes=[np.eye(3)])
        ray=np.c_[x,np.ones(3)]@np.linalg.inv(k).T
        p=R.inv().apply(ray)@k.T
        np.testing.assert_allclose(rotate(x,0,.04,synth,fake),p[:,:2]/p[:,2:],atol=1e-8)
        checks[ride]=dict(mp4_sha=sha,future_gyro_poison=True,known_positive_camera_y_rotation=True,axes_convention='R_rect_left @ imgl_T_imu_R',long_mount='short same-session mount' if ride=='holdout' else 'own')
    write('controls.json',checks)
if __name__=='__main__':main()
