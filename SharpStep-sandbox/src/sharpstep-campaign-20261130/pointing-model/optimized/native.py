"""Single-pass detection on each new exposure. Keep the previously frozen coordinate heads."""
from pathlib import Path
from unittest.mock import patch
import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
s=importlib.util.spec_from_file_location("coordinate_controller",HERE.parent/"native.py")
driver=importlib.util.module_from_spec(s)
s.loader.exec_module(driver)
from model import component, observe


def replace_detector(mode, response):
    parent=driver.install(mode,response)
    geom=parent.__base__
    learned=mode.startswith("learn_")
    class SinglePass(parent):
        def restored_image(self, job, gyro):
            # The frozen geometric parent also segments the image. Call its
            # Photon producer directly and populate exactly the same history.
            photo=super(geom,self).restored_image(job,gyro)
            tic=time.perf_counter_ns()
            i=job["index"]
            if learned:
                ob=observe(photo)
                self.observations[i]=ob
            else:
                ob=component(*cv2.split(photo),(90,36,25))
            center=ob[0] if ob is not None else None
            self.xy[i]=center
            self.latest_rgb=photo
            self.latest_center=float(center[0]) if center is not None else None
            self.observation_ns[i]=time.perf_counter_ns()-tic
            return photo

        def find_box(self, image):
            if image is getattr(self,"latest_rgb",None):
                return self.latest_center
            return driver.prior.replay.ServoVision.find_box(image)
    return SinglePass


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=driver.MODES,required=True)
    p.add_argument("--clip",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--design",type=Path,default=HERE/"design.json")
    p.add_argument("--arm",default="fixed20-photon")
    p.add_argument("--assets",type=Path,default=driver.prior.ROOT/"assets/go2-rough")
    args=p.parse_args()
    case=next(s for s in json.loads(args.design.read_text())["clips"] if s["clip_id"]==args.clip)
    response=np.array(case.get("camera_response",[1.,1.,1.]))
    try:
        with patch.object(driver.prior.base.photon_servo,"PhotonServo",replace_detector(args.mode,response)):
            app=driver.prior.base.native_servo.run(args)
    except BaseException as error:
        inst=driver.prior.live_instance
        if isinstance(error,RuntimeError) and "Unexpected reset at simulator step" in str(error) and inst is not None:
            inst.save_pointing(str(error));traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(0)
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
