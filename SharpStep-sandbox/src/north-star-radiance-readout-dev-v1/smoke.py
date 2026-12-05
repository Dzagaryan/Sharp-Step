"""Run the adapter through the ordinary PhaseCamera on six recorded native frames."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from radiance import accelerated_groups

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"north-star-phase-live-v1"))
from phase_camera import PhaseCamera,base,active_phase
from render import to_uint8


def main():
    source=HERE.parent/"north-star-early-phase-live-v1/cases/edge-confirm-02-right-S0-stop"
    json_read=lambda p:json.loads(p.read_text())
    ident=json_read(source/"identity.json")
    ctl=json_read(source/"controller.json")
    prior=json_read(source/"vision/camera.json")["frames"]
    os.environ.update(SHARPSTEP_RENDER_CPUS="24,25,26,27,28,29",SHARPSTEP_FINISH_CPU="30",
                      SHARPSTEP_PHOTON_TILE_MODE="serial",SHARPSTEP_PHOTON_READ_CPU="31")
    try:
        import cv2
        cv2.setNumThreads(1)
        with tempfile.TemporaryDirectory() as tmp,accelerated_groups(base.WindowCamera) as log,active_phase(0.):
            camera=PhaseCamera(Path(tmp),ident["scene_seed"],"S0",ctl["signal_s"],"stop",None)
            with np.load(source/"physics/trajectory.npz") as z:
                t=z["time_s"];tr=z["camera_position_m"][0];q=z["camera_orientation_wxyz"][0]
                imu=z["imu"][0];j=z["joints"][0];s=z["contacts_n"][0]
            for k,tm in enumerate(t):
                camera.telemetry(tm,imu[k,:3],imu[k,3:],j[k,:12],j[k,12:],s[k])
                camera.sample(tm,tr[k],q[k],None)
                if camera.captured==6:break
            assert camera.captured==6
            for job in camera.complete_jobs:job.result()
            camera.drain_live(tm)
            camera.pool.shutdown();camera.finisher.shutdown();camera.tile_noise.close()
            for i,row in enumerate(camera.live_rows):
                rec=camera.publish_records[i]
                assert rec["raw_sha"]==prior[i]["raw_sha"] and rec["enhanced_sha"]==prior[i]["enhanced_sha"] and rec["clean_sha"]==prior[i]["clean_sha"]
                rr=[r for r in log["groups"] if r["frame"]==i]
                assert sum(r["count"] for r in rr)==24
                assert [r["first"] for r in rr]==np.cumsum([0]+[r["count"] for r in rr[:-1]]).tolist()
            assert len(camera.live_rows)==6
            report=dict(registered_frames=6,exact_clean_raw_enhanced=6,group_count=len(log["groups"]),
                        subposes=sum(r["count"] for r in log["groups"]),witness=log)
            (HERE/"adapter-smoke.json").write_text(json.dumps(report,indent=1)+"\n")
    except Exception:
        raise


if __name__=="__main__":main()
