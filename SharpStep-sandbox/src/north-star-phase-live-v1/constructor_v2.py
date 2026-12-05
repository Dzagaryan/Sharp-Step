"""Exercise the complete phase-camera constructor and its physical sample callback without Isaac."""
from pathlib import Path
import tempfile
import json
import numpy as np

from phase_camera import HERE,PHASE,PhaseCamera,active_phase,base,center

def main():
    base.live.scene_v2.install_renderer()
    case=next((HERE.parent/"north-star-edge-confirm-v1/cases").glob("edge-confirm-02-*-S-stop"))
    identity=json.loads((case/"identity.json").read_text())
    signal=json.loads((case/"controller.json").read_text())["signal_s"]
    with np.load(case/"physics/trajectory.npz") as f:
        t=f["time_s"][:10];pos=f["camera_position_m"][0,:10];quat=f["camera_orientation_wxyz"][0,:10]
        imu,joint,force=f["imu"][0,:10],f["joints"][0,:10],f["contacts_n"][0,:10]
    results=[]
    for name,phase in PHASE.items():
        with tempfile.TemporaryDirectory() as out,active_phase(phase):
            cam=PhaseCamera(Path(out),identity["scene_seed"],name,signal,"stop",(lambda _:None) if name.startswith("P") else None)
            for j,tm in enumerate(t):
                cam.telemetry(tm,imu[j,:3],imu[j,3:],joint[j,:12],joint[j,12:],force[j])
                cam.sample(tm,pos[j],quat[j],imu[j,:3])
            cam.pool.shutdown();cam.finisher.shutdown();cam.tile_noise.close()
            assert cam.captured>=1
            c=center(0,phase)
            assert cam.photon.plan[0]["center_s"]==c
            assert cam.programmed[0]["native_lock_s"]==np.floor((c-.020)*200+1e-8)/200
            assert abs(cam.capture_close[0]-t[np.searchsorted(t,c+.004-1e-9)])<1e-10
            results.append(dict(arm=name,first_center_s=c,first_lock_native_s=cam.programmed[0]["native_lock_s"],
                first_physical_close_tick_s=cam.capture_close[0]))
    (HERE/"constructor-v2.json").write_text(json.dumps(results,indent=2)+"\n")
if __name__=="__main__":main()
