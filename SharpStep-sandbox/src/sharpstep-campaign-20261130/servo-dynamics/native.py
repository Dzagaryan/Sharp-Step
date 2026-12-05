from pathlib import Path
from unittest.mock import patch
import argparse
import importlib.util
import json
import os
import sys
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("optimized_observer",HERE.parent/"pointing-model/optimized/native.py")
observer=importlib.util.module_from_spec(s)
s.loader.exec_module(observer)
core=observer.driver.prior
KINDS={"visual":"learn_visual","imu":"learn_gyro","geometry":"gyro_visual"}

def install(arm,response):
    kind,ks,ds=arm.split("-")
    gain=int(ks)/10
    lead=int(ds)/1000
    parent=observer.replace_detector(KINDS[kind],response)
    class Servo(parent):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            self.prev_estimate=None
            self.velocity=0.

        def steer(self,t,base_yaw):
            cmd=super().steer(t,base_yaw)
            uv=self.steering["u"]
            if uv is not None:
                if self.prev_estimate is not None:
                    at,old=self.prev_estimate
                    dt=t-at
                    assert dt>0
                    beta=-np.expm1(-dt/.060)
                    self.velocity+=beta*((uv-old)/dt-self.velocity)
                self.prev_estimate=(t,uv)
                cmd=float(np.clip(-gain*(uv+lead*self.velocity-250.)/core.replay.FX,-.7,.7))
                self.last_yaw=cmd
                self.steering.update(yaw=cmd)
            self.steering.update(observer=kind,controller_gain=gain,lead_s=lead,estimated_speed=float(self.velocity))
            return cmd
    return Servo

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",required=True);p.add_argument("--clip",required=True)
    p.add_argument("--design",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--assets",type=Path,default=core.ROOT/"assets/go2-rough")
    p.add_argument("--arm",default="fixed20-photon")
    a=p.parse_args()
    case=next(s for s in json.loads(a.design.read_text())["clips"] if s["clip_id"]==a.clip)
    try:
        with patch.object(core.base.photon_servo,"PhotonServo",install(a.mode,np.array(case["camera_response"]))):
            core.base.native_servo.run(a)
    except BaseException as exc:
        inst=core.live_instance
        if isinstance(exc,RuntimeError) and "Unexpected reset at simulator step" in str(exc) and inst is not None:
            inst.save_pointing(str(exc));traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(0)
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
