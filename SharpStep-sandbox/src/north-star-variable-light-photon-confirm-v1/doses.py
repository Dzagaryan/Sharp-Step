"""Independently read all native steps, actual intervention applications and body/optic geometry."""
from pathlib import Path
import argparse
import numpy as np
import importlib.util
sp=importlib.util.spec_from_file_location("switch_score",Path(__file__).resolve().parent/"score.py")
score=importlib.util.module_from_spec(sp);sp.loader.exec_module(score)
from types import SimpleNamespace
audit=SimpleNamespace(phase=score.phase,witness=score.witness,read=score.read,sha=score.sha,ROOT=score.ROOT,design=score.read(score.ROOT/"design.json"))
audit.clips={v["clip_id"]:v for v in audit.design["clips"]}

def run(where):
    rows={}
    d=audit.design
    for route,branch in d["assignments"]:
        s=audit.clips[route]
        cal=audit.witness.route_calibration(audit.ROOT,s,branch,d)
        for v in cal:
            folder=audit.ROOT/"clock"/f'{route}-{branch}-{v["dose"]}'
            bus=audit.read(folder/"bus.json");assert audit.phase.audit.channel(bus,"S",branch) is None
            with np.load(folder/"actual-actions.npz") as a,np.load(folder/"physics/trajectory.npz") as z,np.load(folder/"body-truth.npz") as b:
                t=z["time_s"];mt=a["applied_s"];pos=z["camera_position_m"][0];q=z["camera_orientation_wxyz"][0]
                np.testing.assert_allclose(t,np.arange(697)*.005,rtol=0,atol=1e-9)
                np.testing.assert_array_equal(b["time_s"],t)
                np.testing.assert_allclose(mt,np.arange(174)/50,rtol=0,atol=1e-9)
                cp=z["joint_target_rad"][0,np.searchsorted(t,mt+.005-1e-9)]
                np.testing.assert_array_equal(cp,a["processed_joint_targets_12"])
                np.testing.assert_allclose(a["processed_joint_targets_12"],.25*a["raw_actor_12"]+np.array([.1,-.1,.1,-.1,.8,.8,1.,1.,-1.5,-1.5,-1.5,-1.5],"f4"),rtol=0,atol=2e-7)
                np.testing.assert_array_equal(a["command_body_3"],z["body_command_m_s_rad_s"][0,1:])
                marks=[event for event in bus["events"] if event["kind"]=="motor_written"]
                for mark in marks:
                    j=round(mark["sim_s"]*50)
                    assert mark["actor_sha256"]==audit.sha(a["raw_actor_12"][j]) and mark["joint_sha256"]==audit.sha(cp[j])
                try:geo=dict(valid=True,**audit.phase.audit.geometry(folder,t,pos,q))
                except AssertionError as e:geo=dict(valid=False,reason=str(e))
            v.update(geometry=geo,native_poses=len(t),actor_writes=len(mt),bus_motor_receipts=len(marks),
                     additional_cm=100*(v["excursion_m"]-cal[0]["excursion_m"]))
        rows[route]=cal
    audit.phase.save(where/"doses.json",rows)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    run(parser.parse_args().out)
