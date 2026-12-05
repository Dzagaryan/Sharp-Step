"""Only change the material schedule for GO and the post-enhancement RGB-only detector."""
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent
BASE=RUNS/"north-star-visual-stop-live-v1";MIX=RUNS/"north-star-visual-stop-mixture-v1"
sys.path[:0]=[str(BASE),str(MIX)]
import live
import live_camera
from mixture import MixtureDetector,detect as standard
from live_optics import LiveLamp

class Camera(live_camera.LiveCamera):
    def __init__(self,output,seed,arm,switch):
        self.assignment=arm
        material="go" if arm.endswith("go") else "stop"
        live_camera.detect=MixtureDetector() if arm.startswith("mixture") else standard
        live_camera.LiveLamp=lambda seed,unused,switch:LiveLamp(seed,material,switch)
        super().__init__(output,seed,"S",switch)
        assert self.photon.arm=="S"

    def finish(self):
        super().finish()
        path=self.output/"camera.json";record=json.loads(path.read_text())
        record["assignment"]=self.assignment;record["restoration"]="live-frozen-sensor-only-S"
        src=(MIX/"mixture.py") if self.assignment.startswith("mixture") else (RUNS/"north-star-visual-stop-dev-v1/lamp_detector.py")
        record["rgb_detector_sha256"]=hashlib.sha256(src.read_bytes()).hexdigest()
        path.write_text(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")

class Recorder(live.HostRecorder):
    def finish(self,spec,arm):
        super().finish(spec,arm)
        path=self.out/"controller.json";record=json.loads(path.read_text())
        record.update(assignment=arm,arm=arm,decision_source="delivered_enhanced_RGB",
            world_event="steady_go" if arm.endswith("go") else "red_stop")
        path.write_text(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")

if __name__=="__main__":
    live.ROOT=ROOT;live.LiveCamera=Camera;live.HostRecorder=Recorder
    live.native.D=json.loads((ROOT/"design.json").read_text())
    try:live.main()
    except BaseException:
        traceback.print_exc();sys.stderr.flush();sys.stdout.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
