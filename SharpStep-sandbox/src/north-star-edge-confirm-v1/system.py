"""Use the original paced Go2, camera and natively calibrated braking system."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"north-star-window-live-v1"
spec=importlib.util.spec_from_file_location("edge_baseline_system",BASE/"system.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from pixel_detector import PixelDetector


class ConfirmCamera(base.WindowCamera):
    def __init__(self,out,seed,arm,switch,material,receiver):
        super().__init__(out,seed,"S",switch,material,receiver)
        if arm=="E":
            assert receiver is None
            self.classify=PixelDetector(json.loads((ROOT/"threshold.json").read_text())["threshold"])


if __name__=="__main__":
    base.ROOT=ROOT
    base.D=json.loads((ROOT/"design.json").read_text())
    base.WindowCamera=ConfirmCamera
    try:
        base.main()
        if sys.argv[1]=="live":
            from hashlib import sha256
            folder=ROOT/"cases"/"-".join(sys.argv[2:])/"vision"
            doc=json.loads((folder/"camera.json").read_text())
            doc["optical_arm"]="S"
            doc["detector"]=sys.argv[4]
            doc["classifier_sources"]={p.name:sha256(p.read_bytes()).hexdigest() for p in
                ([ROOT/"pixel_detector.py",ROOT/"threshold.json",ROOT.parent/"north-star-edge-signal-v1/edge.py"] if sys.argv[4]=="E" else [])
            }
            base.write(folder/"camera.json",doc)
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
