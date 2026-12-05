"""Stationary geometry, moving target, shear directions, fixed camera and saved output cross-check."""
from pathlib import Path
import json
import sys
import hashlib
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from design import D,dump
import importlib.util
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
base=load('rigid_reference_integration',D.parent/'rigid-inspection/native.py')
cam=load('moving_raw_camera',D/'camera.py')
def main():
    c=json.loads((D/'dev/design.json').read_text())['clips'][0]
    p=np.array([.25,-.11,.42]);R=Rotation.from_euler('zyx',[.03,-.01,.02]).as_matrix()
    obj=cam.Stage(base.scene,p,R,c)
    table=[];times=np.array([0.,.20,.60,1.10])
    for t in times:
        im=obj.draw(t,p,R);xy,z=obj.truth(t,p,R)
        small=cv2.resize(im,(192,108),interpolation=cv2.INTER_AREA).astype('f4')
        ok,detect,*_=base.tracker.localize(small,obj.template)
        assert ok;err=float(np.linalg.norm(detect-xy))
        assert err<.65
        table.append(dict(t=float(t),x=xy[0],distance=float(z),sharp_localizer_error_px192=err))
    before,_=obj.truth(times[1],p,R)
    a,_=obj.truth(times[1],p+R[:,1]*.03,R)
    b,_=obj.truth(times[1],p,R@Rotation.from_rotvec([0,0,.03]).as_matrix())
    assert a[0]>before[0]+3 and b[0]>before[0]+3
    sensor=cam.sensor(im,c['seed'],0);assert len(sensor)==124416 and cam.sensor(im,c['seed'],0)==sensor
    v=cam.Tiny('reg5edge',50,20);out=v.process(sensor);v.close()
    assert out.shape==(216,384,3) and np.ptp(out)>35
    dump(D/'geometry-check.json',dict(fixed_camera=table,axis_check=dict(move_left_px=float(a[0]-before[0]),yaw_left_px=float(b[0]-before[0])),raw_bytes=len(sensor),std=float(np.std(out)),sha256=hashlib.sha256(sensor).hexdigest()))
if __name__=='__main__':main()
