"""Match the 40-TRAIN offline program at every cutoff of an existing 900-frame route."""
import json
import os
from pathlib import Path
import sys
import tempfile

os.sched_setaffinity(0,{24,25})
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/"control_gs"))
import numpy as np
from heads import LiveHead
from run_case import InputIsolatedCamera


def main():
    prev=ROOT.parent/"north-star-sustained-command-only-v1"
    log=json.loads((prev/"sustain-01.json").read_text())
    source=ROOT.parent/"north-star-sustained-live-v1/cases/sustain-01-motion_c-photon_c/physics/trajectory.npz"
    with np.load(source) as z:
        ticks=z["time_s"]
        events={round(t*200):i for i,t in enumerate(z["body_command_policy_use_s"]) if t>=-1e-9}
        imu,qdq,contacts=z["imu"][0],z["joints"][0],z["contacts_n"][0]
        body,joints=z["body_command_m_s_rad_s"][0],z["joint_target_issued_rad"][0]
    with tempfile.TemporaryDirectory() as tmp:
        for arm in "BASC":
            ph=LiveHead(tmp,1418761,"sensor",900,capture="motion_"+arm.lower(),restoration="photon_"+arm.lower(),light=1000)
            outer=object.__new__(InputIsolatedCamera)
            outer.photon=ph
            assert hasattr(outer,"telemetry")== (arm in ("C","S"))
            assert not hasattr(outer,"stance")
            for j,t in enumerate(ticks):
                if hasattr(outer,"telemetry"):
                    outer.telemetry(t,imu[j,:3],imu[j,3:],qdq[j,:12],qdq[j,12:],contacts[j])
                i=len(ph.plan)
                if i<900:
                    r=log["per_frame_records"]["forty_"+arm][i]
                    if t>=r["lock_s"]-1e-8:
                        ms,reason=ph.choose(r["lock_s"])
                        assert ms==r["exposure_ms"] and bool(ph.motion.last_valid)==r["history_valid"]
                        ph.plan[i]={}
                if j in events:
                    k=events[j]
                    outer.issued(t,body[k],joints[k])
            actual={k for k,v in ph.motion.channels.items() if v.records}
            assert actual=={"B":{"cmd"},"A":{"cmd","target"},"S":{"imu","stance","joint"},"C":{"cmd","target","imu","stance","joint"}}[arm]
            assert len(ph.plan)==900
    (ROOT/"adapter-qa.json").write_text(json.dumps({"verified_40_train_cutoff_decisions":3600,
        "actual_ingress_channels_exact_match":True,"B_A_undelivered_telemetry_callbacks":True,
        "source":"completed sustain-01; no new physics"},indent=2)+"\n")


if __name__=="__main__":
    main()
