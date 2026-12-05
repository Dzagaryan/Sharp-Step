"""Verify true PhysX step cadence, paid host-clock debt, actual optical packets and actuation."""
import json
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text())
def q(v,p):return float(np.percentile(v,p,method="inverted_cdf"))
def samples(folder,rate):
    meta=read(folder/"physics/metadata.json")
    assert meta["provenance"]["physics"]=="PhysX CPU" and not meta["reset_environments"]
    assert abs(meta["sample_dt_s"]-1/rate)<1e-9 and abs(meta["controller_dt_s"]-.02)<1e-9
    with np.load(folder/"physics/trajectory.npz") as z,np.load(folder/"native-clock.npz") as a,np.load(folder/"actual-actions.npz") as actions:
        t=z["time_s"];imu=z["imu"][0];mt=actions["applied_s"]
        np.testing.assert_allclose(t,np.arange(1+round(3.48*rate))/rate,rtol=0,atol=1e-9)
        np.testing.assert_array_equal(a["relative_s"],t)
        np.testing.assert_array_equal(np.diff(a["physics_steps"]),np.ones(len(t)-1))
        np.testing.assert_allclose(a["imu_dt_s"],1/rate,rtol=0,atol=7e-9)
        np.testing.assert_allclose(np.diff(a["imu_clock_s"]),1/rate,rtol=0,atol=8e-7)
        actual=a["imu_clock_s"]==a["imu_measurement_s"]
        picked=np.flatnonzero(actual)
        idx=np.arange(len(t))
        np.testing.assert_array_equal(picked,idx[(idx%(rate//100)==0)|(idx%(rate//100)==rate//100-1)])
        np.testing.assert_array_equal(z["diagnostic_time_s"],t[::rate//100])
        np.testing.assert_allclose(mt,np.arange(174)/50,rtol=0,atol=1e-9)
        assert actions["raw_actor_12"].shape==actions["processed_joint_targets_12"].shape==(174,12)
        np.testing.assert_array_equal(actions["processed_joint_targets_12"],z["joint_target_issued_rad"][0,1:])
        np.testing.assert_array_equal(actions["command_body_3"],z["body_command_m_s_rad_s"][0,1:])
        return dict(physics_samples=len(t),actual_native_imu_refreshes=len(picked),diagnostic_rows=len(imu),genuinely_changed_imu=int(np.any(np.diff(imu,axis=0)!=0,axis=1).sum()),
            native_steps_per_actor=rate//50,actuations=len(mt),actual_step_s=meta["sample_dt_s"],actor_dt_s=meta["controller_dt_s"])


def pace(folder,rate,limits):
    real=samples(folder,rate)
    doc=read(folder/"wall-clock.json");cam=read(folder/"vision/camera.json")
    design=read(folder.parents[1]/"design.json");arm=read(folder/"identity.json")["arm"]
    with np.load(folder/"wall-clock.npz") as w,np.load(folder/"vision/motor-rgb.npz") as rgb,np.load(folder/"vision/exposure-clock.npz") as frames:
        t=w["native_time_s"];host=w["observed_host_monotonic_s"];ts=frames["center_observed_host_s"]
        debt=(host-doc["epoch_monotonic_s"]-t)*1000
        ack=rgb["frame_id"].tolist()
        assert ack==[i for i,r in enumerate(cam["frames"]) if r["ack_native_s"] is not None]
        assert len(cam["frames"])==102 and rgb["enhanced_rgb"].shape==(len(ack),216,384,3)
    result=dict(arm=arm,rate=rate,rtf=float((t[-1]-t[0])/(host[-1]-host[0])),fps=float(101/(ts[-1]-ts[0])),
                debt_p95_ms=q(debt,95),debt_max_ms=float(max(debt)),terminal_debt_ms=float(debt[-1]),period_p95_ms=q(np.diff(ts)*1000,95),
                period_max_ms=float(max(np.diff(ts)*1000)),acks=len(ack),native=real)
    checks=dict(rtf=result["rtf"]>=limits["min_rtf"],fps=result["fps"]>=limits["min_fps"],p95_debt=result["debt_p95_ms"]<=limits["max_p95_native_debt_ms"],
                terminal_debt=result["terminal_debt_ms"]<=limits["max_terminal_debt_ms"],p95_period=result["period_p95_ms"]<=limits["max_p95_period_ms"],ack=len(ack)>=limits["min_acks"])
    result.update(checks=checks,eligible=all(checks.values()))
    return result
