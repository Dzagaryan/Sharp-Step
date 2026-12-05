"""Frozen S0/E6 optical transfer and native action-clock counterfactuals."""
import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
JOINT = ROOT.parent / "north-star-phase-edge-joint-v1"
spec = importlib.util.spec_from_file_location("frozen_joint_collector", JOINT / "system.py")
joint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(joint)
phase = joint.native
window = phase.base
OriginalCamera = phase.PhaseCamera
ARMS = {"S0": 0., "E6": .006}


def read(path):
    return json.loads(path.read_text())


def make_camera(out, seed, assignment, switch, material, receiver):
    assert receiver is None
    cls = joint.JointCamera if assignment == "E6" else OriginalCamera
    cam = cls(out, seed, assignment, switch, material, receiver)
    assert cam.shutter == cam.photon.arm == "S" and cam.receiver is None
    assert cam.camera_phase_s == cam.photon.camera_phase_s == ARMS[assignment]
    assert type(cam.classify) is (joint.pixel_detector.PixelDetector if assignment == "E6" else joint.mixture.MixtureDetector)
    return cam


def check_native(case, design, route, branch, arm, live):
    """Validate clocks and emitted actions once the complete trajectory has been written."""
    bus = read(case/"bus.json")
    assert bus["roles"] == ["motor"]
    assert {v["kind"] for v in bus["events"]} == {"issued", "motor_received", "motor_written"}
    issued, receipt = [v for v in bus["events"] if v["kind"]!="motor_written"]
    assert (issued["kind"], receipt["kind"]) == ("issued", "motor_received")
    assert receipt["packet"] == issued["packet"] and receipt["wire_sha256"] == issued["wire_sha256"]
    packet = issued["packet"]
    assert [packet[k] for k in ("issued_sim_s", "apply_sim_s", "end_sim_s", "yaw_rad_s")] == [1.14,1.20,1.80,design["branches"][branch]]
    with np.load(case/"actual-actions.npz") as a, np.load(case/"physics/trajectory.npz") as z:
        t = a["applied_s"]; actor = a["raw_actor_12"]; target = a["processed_joint_targets_12"]
        body = a["command_body_3"]; frames = a["frame_id"]; sample_s = z["time_s"]
        applied_host = a["applied_host_monotonic_s"] if live else None
        assert actor.shape == target.shape == (174, 12) and np.isfinite(actor).all()
        np.testing.assert_allclose(t, np.arange(174)/50., rtol=0, atol=1e-8)
        np.testing.assert_allclose(sample_s, np.arange(697)/200., rtol=0, atol=1e-8)
        k = np.searchsorted(sample_s, t+.005-1e-9)
        np.testing.assert_allclose(z["joint_target_rad"][0,k], target, rtol=0, atol=2e-7)
        yaw = np.where((t>=1.2-1e-9)&(t<1.8-1e-9)&(body[:,0]!=0), packet["yaw_rad_s"], 0.)
        np.testing.assert_allclose(body[:,2], yaw, rtol=0, atol=1e-7)
    for v in bus["events"]:
        if v["kind"]=="motor_written":
            j=round(v["sim_s"]*50)
            assert v["actor_sha256"]==window.sha(actor[j]) and v["joint_sha256"]==window.sha(target[j])
            np.testing.assert_array_equal(v["actual_body"],body[j])
    if not live:
        clock = read(case/"clock.json")
        expected = None if arm=="omit" else int(np.ceil(route["signal_s"]*50-1e-8)) + int(arm)//20
        assert clock["signal"] == route["signal_s"] and clock["brake_tick"] == expected
        mask = np.flatnonzero(frames==-2)
        assert np.array_equal(mask, [] if expected is None else [expected])
        if expected is None:
            assert not clock["actual_markers"]
        else:
            [marker] = clock["actual_markers"]
            assert marker["sha"] == window.sha(actor[expected]) and marker["t_s"] == t[expected]
            assert body[expected-1,0]>0 and np.all(body[expected:,0]==0)
        return
    cpath = case/"vision/camera.json"; chart = read(cpath)
    assert chart["assignment"] == arm and not chart["preview_available"] and chart["policy"] == "S"
    if arm=="S0":
        hashes = {p.name:sha256(p.read_bytes()).hexdigest() for p in
                  (Path(joint.mixture.__file__),Path(joint.lamp_detector.__file__))}
        assert chart["rgb_detector_sha256"] == hashes["mixture.py"]
        chart.update(detector="S0",detector_class="MixtureDetector",detector_threshold=None,
                     classifier_sources=hashes,base_rgb_detector_sha256=hashes["mixture.py"])
        window.write(cpath,chart)
    else:
        assert chart["detector"]=="E6" and chart["detector_class"]=="PixelDetector" and chart["detector_threshold"]==joint.THRESHOLD
    ctl = read(case/"controller.json")
    assert ctl["signal_s"] == route["signal_s"]
    with np.load(case/"vision/exposure-clock.npz") as sc:
        np.testing.assert_array_equal(sc["center_native_s"],(np.arange(102)+.5)/30+ARMS[arm])
        assert float(sc["event_native_s"]) == route["signal_s"]
    for row in chart["frames"]:
        if row["ack_wall_s"] is not None:
            i = round(row["ack_native_s"]*50)
            assert row["ack_actor_sha256"] == window.sha(actor[i]) and row["ack_wall_s"] == applied_host[i]
            assert row["consumer_rgb_sha256"] == row["enhanced_sha"]
    idx = np.flatnonzero(frames>=0)
    write = ctl["actual_stop_write"]
    if write is None:
        assert len(idx)==0
    else:
        [i] = idx
        r = chart["frames"][int(frames[i])]
        assert r["decision"]=="stop" and r["first_stop_action"] and r["frame_id"]==write["frame_id"]
        assert r["ack_wall_s"]==write["host_monotonic_s"]==applied_host[i]
        assert r["ack_actor_sha256"]==write["actor_sha256"]==window.sha(actor[i]) and body[i,0]==0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="mode",required=True)
    camera = cmds.add_parser("live")
    clock = cmds.add_parser("clock")
    for sub in (camera,clock):
        sub.add_argument("route");sub.add_argument("branch")
    camera.add_argument("arm",choices=tuple(ARMS));camera.add_argument("stimulus",choices=("stop","go"))
    clock.add_argument("arm",metavar="DOSE")
    args = parser.parse_args()
    design = read(ROOT/"design.json")
    route = next(r for r in design["clips"] if r["clip_id"]==args.route)
    parts = [args.route,args.branch,args.arm]
    live = args.mode=="live"
    if live:
        parts.append(args.stimulus)
        with patch.object(phase,"ROOT",ROOT),patch.object(phase,"PHASE",ARMS),patch.object(phase,"PhaseCamera",make_camera):
            phase.main()
    else:
        with patch.object(window,"ROOT",ROOT),patch.object(window,"D",design):
            window.main()
    check_native(ROOT/("cases" if live else "clock")/"-".join(parts), design, route, args.branch, args.arm, live)


if __name__=="__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
