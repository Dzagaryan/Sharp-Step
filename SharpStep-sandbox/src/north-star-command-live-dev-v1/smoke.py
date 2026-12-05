"""Synthetic camera-only wiring test on E24-25, without starting any physics engine."""
import os
os.sched_setaffinity(0,{24,25})
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
os.environ.update(SHARPSTEP_RENDER_CPUS="24",SHARPSTEP_FINISH_CPU="25",SHARPSTEP_PHOTON_TILE_MODE="parallel",
                  SHARPSTEP_PHOTON_READ_CPU="24",SHARPSTEP_PHOTON_SHOT_CPUS="25,24")
import json
import tempfile
from pathlib import Path
import numpy as np
import run_case
run_case.photon_servo.PhotonServo=run_case.LiveHead


def main():
    checks={}
    for arm in "BASC":
        with tempfile.TemporaryDirectory() as destination:
            v=run_case.InputIsolatedCamera(destination,15,3,1,24,3.,"motion_"+arm.lower(),"photon_"+arm.lower(),1000)
            paced=run_case.auditor.AuditedServo(v)
            actions=np.ones(12,dtype="f4")
            gyro=np.zeros(3,dtype="f4")
            for tick in range(41):
                t=tick*.005
                if hasattr(paced,"telemetry"):
                    paced.telemetry(t,gyro,gyro,actions,actions,np.zeros(4,dtype="f4"))
                p=np.array([.001*t,.0,.5])
                paced.sample(t,p,np.array([1.,0.,0.,0.]),gyro)
                if tick%4==0:
                    yaw=paced.steer(t,0.)
                    paced.issued(t,np.array([0.,0.,yaw]),actions)
                    paced.applied(t,yaw,actions)
            paced.finish()
            dst=Path(destination)
            j=json.loads((dst/"optical-ingress.json").read_text())
            s=json.loads((dst/"photon-stages.json").read_text())
            assert s["capture"]=="motion_"+arm.lower() and len(s["frames"])==3
            assert j["arm"]==arm and j["telemetry_callbacks"]==(41 if arm in ("S","C") else 0)
            assert (dst/"all-actor-applications.npz").is_file()
            checks[arm]=dict(images=3,samples=41,channels=sorted(j["signals"]),has_actual_actor_trace=True)
    path=Path(__file__).resolve().parent/"synthetic-camera-qa.json"
    path.write_text(json.dumps(dict(synthetic=True,simulator_started=False,cpus=[24,25],arms=checks),indent=2)+"\n")


if __name__=="__main__":
    main()
