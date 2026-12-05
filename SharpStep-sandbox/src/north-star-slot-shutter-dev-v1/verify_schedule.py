"""Fail acquisition immediately when the actually programmed integration differs from the assigned one."""
import json
from pathlib import Path
import sys

case = Path(sys.argv[1])
branch, mode = sys.argv[2:]
stage = json.loads((case/"vision/photon-stages.json").read_text())
choices = [row for row in json.loads((case/"preview-events.json").read_text())["events"] if row["kind"]=="slot_choice"]
assert len(choices) == 90
for i, row in enumerate(choices):
    enabled = mode=="grid" or mode=="command" and branch!="hold" and i<54
    want = 6 if enabled and i>=36 and i%3==0 else 8
    assert row["frame_id"] == i and row["mode"] == mode
    assert row["exposure_ms"] == want == stage["plans"][str(i)]["exposure_ms"]
    assert row["sim_s"] <= row["center_s"]-want/2000.
