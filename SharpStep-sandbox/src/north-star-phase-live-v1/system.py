"""Native launcher for one of the four preassigned camera phase and ingress combinations."""
import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

from phase_camera import PHASE,PhaseCamera,active_phase,base,export_clocks

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("live",))
    parser.add_argument("route");parser.add_argument("branch")
    parser.add_argument("arm",choices=tuple(PHASE));parser.add_argument("stimulus",choices=("stop","go"))
    a=parser.parse_args()
    design=json.loads((ROOT/"design.json").read_text())
    row=[a.route,a.branch,a.arm,a.stimulus]
    if row not in design["order"]:
        raise ValueError(f"Unassigned phase run {row}")
    route=next(r for r in design["clips"] if r["clip_id"]==a.route)
    out=ROOT/"cases"/"-".join(row)
    out.mkdir(exist_ok=True,parents=True)
    if (out/"identity.json").exists():raise FileExistsError(out)
    phase=PHASE[a.arm];preview=a.arm.startswith("P")
    assert phase==design["camera_phase_s"][a.arm]
    base.write(out/"identity.json",dict(route=a.route,branch=a.branch,arm=a.arm,stimulus=a.stimulus,seed=route["seed"],
              scene_seed=route["scene_seed"],camera_phase_s=phase,preview_available=preview))
    base.live.native.D=dict(design,speed_m_s=route["speed"])
    bus=base.Bus(design["branches"][a.branch],"C" if preview else "S")
    receiver=(lambda t:bus.receive("observer",t)) if preview else None
    import cv2
    cv2.setNumThreads(1)
    base.live.scene_v2.install_renderer()
    with active_phase(phase):
        camera=PhaseCamera(out/"vision",route["scene_seed"],a.arm,route["signal_s"],a.stimulus,receiver)
        rec=base.WindowRecorder(camera,base.ForwardController(lambda:camera.first_stop,0),out,bus)
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,device="cpu")
        import torch
        torch.set_num_threads(1)
        envs=import_module("isaaclab.envs");factory=envs.ManagerBasedRLEnv
        def create(cfg):
            base.live.scene_v2.add_colliders(cfg);rec.env=factory(cfg);return rec.env
        with patch.object(envs,"ManagerBasedRLEnv",create):
            base.collect.collect(SimpleNamespace(clip=a.route,output=out/"physics",assets=base.PROJECT/"assets/go2-rough",
                design=ROOT/"design.json"),rec)
        rec.finish(route,"go" if a.stimulus=="go" else "d0")
    base.write(out/"bus.json",dict(roles=sorted(bus.channels),events=bus.events))
    for ch in bus.channels.values():ch.close()
    for name in ("controller.json","vision/camera.json"):
        file=out/name;doc=json.loads(file.read_text())
        doc.update(arm=a.arm,assignment=a.arm,branch=a.branch,material=a.stimulus,camera_phase_s=phase,
            preview_available=preview,policy="C_active" if preview else "S",optical_arm="S",post_modalities="S",restoration="Photon S")
        base.write(file,doc)
    export_clocks(out,phase)


if __name__=="__main__":
    try:main()
    except Exception:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
