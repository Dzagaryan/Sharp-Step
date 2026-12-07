"""Independently audit the simulator sensor and command clocks in every corpus motion."""
import argparse
import json
from pathlib import Path
import numpy as np


def check_clip(root, design):
    name=design["clip_id"]
    metadata=json.loads((root/"motion"/f"{name}.json").read_text())
    errors=[]
    def require(value, note):
        if not value:
            errors.append(note)
    with np.load(root/"motion"/f"{name}.npz",allow_pickle=False) as a:
        clock=a["time_s"]
        eps=1.e-7
        require(len(clock)==1001 and np.allclose(np.diff(clock),.005,rtol=0,atol=eps),"200-Hz inclusive physics clock")
        for field,shape in {"imu":(1001,6),"joints":(1001,24),"foot_position_b_m":(1001,4,3),
                            "contacts_n":(1001,4),"joint_target_rad":(1001,12),"command":(1001,3)}.items():
            val=a[field]
            require(val.shape==shape and np.isfinite(val).all(),field)
        for stream in ("imu","proprioception"):
            measured=a[f"{stream}_measured_s"]
            available=a[f"{stream}_available_s"]
            require(np.array_equal(measured,clock) and np.array_equal(available,clock),f"{stream} zero transport observer")
        need_imu=a["first_imu_sample_after_application_s"]
        for prefix,sig,dimensions,usage in (("body_command","body_command_m_s_rad_s",3,"policy_use"),
                                            ("joint_target","joint_target_issued_rad",12,"applied")):
            issued=a[f"{prefix}_issued_s"]
            available=a[f"{prefix}_available_s"]
            applied=a[f"{prefix}_{usage}_s"]
            require(len(issued)==len(available)==len(applied) and np.isfinite(issued).all(),f"{prefix} length")
            require(np.allclose(np.diff(issued),.020,rtol=0,atol=eps),f"{prefix} 50-Hz clock")
            require(issued[0] <= 0 and issued[-1] >= 4.98-eps,f"{prefix} coverage")
            require(np.all(available>=issued-eps) and np.allclose(applied,issued,atol=eps,rtol=0),f"{prefix} causality")
            values=a[sig]
            require(values.shape==(len(issued),dimensions) and np.isfinite(values).all(),sig)
        issued=a["joint_target_issued_s"]
        require(np.allclose(need_imu-issued,.005,rtol=0,atol=eps),"first post-application physics sample")
        require(metadata["seed"]==design["seed"] and metadata["physical_measurements"],"seed and simulation provenance")
        return {"clip_id":name,"split":design["split"],"physical_samples":len(clock),"issued_body_events":len(a["body_command_issued_s"]),
                "issued_joint_events":len(issued),"first_imu_after_joint_median_ms":float(1000*np.median(need_imu-issued)),"failures":errors}


if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("root",type=Path)
    cmd.add_argument("--output",type=Path,required=True)
    args=cmd.parse_args()
    design=json.loads((args.root/"design.json").read_text())
    rows=[check_clip(args.root,r) for r in design["clips"]]
    passed=all(not r["failures"] for r in rows) and len(rows)==60
    report={"scope":"Post-registration data integrity audit. Identity observer delay in source is simulated and experimental replay can add transport. The 5ms value is time to next logged physics tick.",
            "passed":passed,"total_recorded_ticks":sum(r["physical_samples"] for r in rows),
            "total_body_events":sum(r["issued_body_events"] for r in rows),"total_joint_events":sum(r["issued_joint_events"] for r in rows),"clips":rows}
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print("PASS" if passed else "FAIL",len(rows),"rollouts")
    raise SystemExit(0 if passed else 1)
