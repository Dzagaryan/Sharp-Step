"""Freeze a paired comparison of acquisition backends, with one common fast restorer."""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
design = json.loads((ROOT.parent / "north-star-readout-live-dev-v1/design.json").read_text())
arms = ["Sm6", "Pm6", "Sm6x", "Pm6x"]
design["arms"] = arms
design["camera_phase_s"] = {arm: -.006 for arm in arms}
design["order"] = [[route, branch, arm, material]
                   for route, branch in design["assignments"]
                   for arm in arms for material in ("stop", "go")]
random.Random(261105).shuffle(design["order"])
assert len(design["assignments"]) == 2 and len(design["order"]) == 16
(ROOT / "design.json").write_text(json.dumps(design, indent=2) + "\n")
