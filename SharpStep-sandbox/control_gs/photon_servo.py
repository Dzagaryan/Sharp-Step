"""Precompute the motion warp before a calibrated short, noisy global exposure."""
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from active_servo import ActiveServoVision
from photon_restore import filter_rgb
from render import CX,CY,FX,write_json


class PhotonServo(ActiveServoVision):
    def __init__(self,*args,capture,restoration,**kwargs):
        self.kind=restoration
        internal={"photon":"raw","photon_raw":"raw","photon_s":"sensor_pre","photon_c":"fusion_pre"}[restoration]
        super().__init__(*args,capture=capture,restoration=internal,**kwargs)
        self.startup_exposure=8
        self.maps={}
        for name in ("photon_servo.py","photon_restore.py","stream_restore_gs.py"):
            self.source_sha256[name]=hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()

    @staticmethod
    def endpoints(pose, ms):
        knots=np.linspace(-1.,1.,5)
        target=np.array([-ms/20.,ms/20.])
        return np.stack([np.interp(target,knots,col) for col in pose.T],axis=1)

    def pixel_positions(self,points,pose):
        result=[]
        for end in pose:
            rot=Rotation.from_rotvec(end[3:]).as_matrix()
            xyz=(points-end[:3])@rot
            scale=-FX/np.maximum(xyz[...,0],.1)
            result.append(np.stack((CX+xyz[...,1]*scale,CY+xyz[...,2]*scale),axis=-1))
        return result

    def choose(self,lock):
        if self.capture not in ("motion_s","motion_c"):
            return super().choose(lock)
        center=(len(self.plan)+.5)/30
        pose=self.motion.predict(center,lock,mode="C_joint" if self.capture=="motion_c" else "S_joint")
        if not self.motion.last_valid:
            return 8,"startup-fixed"
        a,b=self.pixel_positions(self.decoder.points[::36,::48],self.endpoints(pose,8))
        trail=np.linalg.norm(a-b,axis=-1)
        return (2 if np.quantile(trail,.75)>=1.5 else 8),self.capture

    def prepare_exposures(self,t):
        before=len(self.plan)
        super().prepare_exposures(t)
        for i in range(before,len(self.plan)):
            plan=self.plan[i]
            pose=plan["pose"]
            if pose is None or not np.any(pose):
                self.maps[i]=None
                continue
            start=time.perf_counter_ns()
            maps=[]
            for end in self.endpoints(pose,plan["exposure_ms"]):
                rot=Rotation.from_rotvec(end[3:]).as_matrix().astype("f4")
                xyz=cv2.transform(self.decoder.points-end[:3].astype("f4"),rot.T)
                scale=-FX/np.maximum(xyz[:,:,0],.1)
                u=(CX+xyz[:,:,1]*scale).astype("f4")
                v=(CY+xyz[:,:,2]*scale).astype("f4")
                maps.append(cv2.convertMaps(u,v,cv2.CV_16SC2))
            self.maps[i]=maps
            cost=(time.perf_counter_ns()-start)/1e9
            self.service_free=max(t,self.service_free)+cost
            plan.update(geometry_cost_ms=cost*1000,pose_computed_s=self.service_free)

    def restored_image(self,job,gyro):
        if self.kind=="photon_raw":
            return job["raw"]
        i=job["index"]
        clean=filter_rgb(job["raw"],self.light,self.exposure_ms(i))
        maps=self.maps.pop(i,None)
        if maps is None:
            return clean
        a,b=[cv2.remap(clean,*m,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for m in maps]
        mean=cv2.addWeighted(a,.5,b,.5,0)
        gain=float(self.decoder.weights[-1])
        return cv2.addWeighted(clean,1.+gain,mean,-gain,0)

    def finish(self):
        super().finish()
        path=self.output/"active-camera.json"
        obj=json.loads(path.read_text())
        obj["restoration"]=self.kind
        obj["motion_residual_gain"]=float(self.decoder.weights[-1])
        write_json(path,obj)
