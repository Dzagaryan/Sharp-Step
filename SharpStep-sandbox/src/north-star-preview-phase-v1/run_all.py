"""Recompute all completed development fork recordings through the registered phase scoring."""
import json
import sys
from pathlib import Path

import replay

here = Path(__file__).resolve().parent
forks = here.parent / "north-star-preview-forks-v1"
design = replay.read(forks / "design.json")
seeds = {s["clip_id"]: s["scene_seed"] for s in design["clips"]}
replay.cv2.setNumThreads(1)
outputs = {}
for route, branch in design["order"]:
    case_id = f"{route}-{branch}"
    case = forks / "cases" / case_id
    if not (case / "vision/photon-stages.json").exists() or not (case/"physics/trajectory.npz").exists():
        print(case_id, "pending", flush=True)
        continue
    out = here/"scores"/f"{case_id}.json"
    if "--resume" not in sys.argv or not out.exists():
        replay.save(out, replay.case_score(case, seeds[route]))
    outputs[case_id] = replay.read(out)
    print(case_id, len(outputs[case_id]["native_gs8_matches"]), flush=True)
if len(outputs) == len(design["order"]):
    replay.save(here/"summary.json", replay.summarize(outputs))
