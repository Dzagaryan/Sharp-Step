"""Enroll new seeds in the frozen two-domain design; check observer equivalence on old frames."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from model import component,observe
from replay import detect

source=(HERE.parent/"register.py").read_text()
source=source.replace('here = Path(__file__).resolve().parent','here = destination')
source=source.replace('here.parent/"closed-loop-pointing/design.json"','here.parents[1]/"closed-loop-pointing/design.json"')
source=source.replace('97284001+i','97394001+i').replace('f"predict-','f"predict-opt-')
exec(compile(source,"new_native_seeds","exec"),{"destination":HERE})
routes=json.loads((HERE.parent/"design.json").read_text())["clips"]
count=missing=0
for r in routes[::5]:
    with np.load(HERE.parent/"runs"/r["clip_id"]/"learn_visual/vision/frames.npz") as z:
        for img in z["output"]:
            point=detect(img)
            ob=observe(img)
            simple=component(*cv2.split(img),(90,36,25))
            if point is None:
                assert ob is None and simple is None
                missing+=1
            else:
                np.testing.assert_array_equal(point,ob[0])
                np.testing.assert_array_equal(point,simple[0])
            count+=1
(HERE/"equivalence.json").write_text(json.dumps(dict(images=count,absent=missing,mismatches=0))+"\n")
