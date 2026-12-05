"""Rebuild the deployed second, motion-compensated Photon S stage for SHA parity."""
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from photon_servo import PhotonServo
from render import CX,CY,FX
from servo_motion import ServoMotion
from stream_restore_gs import FastGSDecoder
from shared import lock_time

class ArchiveDecoder:
    def __init__(self,path):
        self.predictor=ServoMotion()
        # PublicationCamera instantiates LiveHead('S'), which swaps the pre-open coefficients.
        weights=Path(__file__).resolve().parent.parent/'north-star-sustained-command-only-v1'/'forty-S.npz'
        with np.load(weights) as f:
            self.predictor.models['open','S_joint']=tuple(f[k] for k in ('mean','scale','weights','intercept'))
        with np.load(path) as f:
            t=f['time_s'];imu=f['imu'][0];q=f['joints'][0];ct=f['contacts_n'][0]
        for i,s in enumerate(t):
            self.predictor.telemetry(float(s),imu[i,:3],imu[i,3:],q[i,:12],q[i,12:],ct[i])
        self.decoder=FastGSDecoder()

    def restore(self,raw,frame,ms):
        center=(frame+.5)/30
        pred=self.predictor.predict(center,lock_time(center),'S_joint')
        mock=PhotonServo.__new__(PhotonServo)
        mock.kind='photon_s';mock.decoder=self.decoder;mock.maps={};mock.light=1000
        mock.plan={frame:{'exposure_ms':ms}}
        if np.any(pred):
            maps=[]
            for end in PhotonServo.endpoints(pred,ms):
                rot=Rotation.from_rotvec(end[3:]).as_matrix().astype('f4')
                loc=cv2.transform(self.decoder.points-end[:3].astype('f4'),rot.T)
                scale=-FX/np.maximum(loc[:,:,0],.1)
                u=(CX+loc[:,:,1]*scale).astype('f4');v=(CY+loc[:,:,2]*scale).astype('f4')
                maps.append(cv2.convertMaps(u,v,cv2.CV_16SC2))
            mock.maps[frame]=maps
        return mock.restored_image(dict(raw=raw,index=frame),None)
