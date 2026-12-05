import json
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent
BASE=RUNS/"north-star-visual-stop-live-v1";MIX=RUNS/"north-star-visual-stop-mixture-v1"
sys.path[:0]=[str(BASE),str(MIX)]
import live
from publish_camera import PublicationCamera

class Recorder(live.HostRecorder):
    def finish(self,spec,arm):
        super().finish(spec,arm)
        path=self.out/"controller.json";data=json.loads(path.read_text())
        data.update(assignment=arm,arm=arm,decision_source="delivered_classified_immutable_RGB",
            world_event="steady_go" if arm.endswith("go") else "red_stop")
        path.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")

if __name__=="__main__":
    live.ROOT=ROOT;live.LiveCamera=PublicationCamera;live.HostRecorder=Recorder
    live.native.D=json.loads((ROOT/"design.json").read_text())
    try:live.main()
    except BaseException:
        traceback.print_exc();sys.stderr.flush();sys.stdout.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
