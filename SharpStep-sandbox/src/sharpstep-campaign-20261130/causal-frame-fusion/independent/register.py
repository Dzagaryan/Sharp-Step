"""Use the established balanced Go2 trajectories and previously unused seeds."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2]
OLD = RUNS/"sharpstep-campaign-20261128"
source = (OLD/"specialist-confirm/register.py").read_text()
body = source[source.index("profiles ="):source.index("assert not {c[")]
for old, new in (("range(1800)", "range(45)"), ("94470001", "96273001"), ("specialist-native", "fusion-native")):
    assert body.count(old)==1
    body = body.replace(old, new)
ctx = {"np":np}
exec(compile(body, "balanced_native_assignments", "exec"), ctx)
clips = ctx["clips"]
seeds = {s["seed"] for s in clips}
for path in RUNS.rglob("design.json"):
    if HERE in path.parents:
        continue
    try:
        data = json.loads(path.read_text())
    except (ValueError, UnicodeError):
        continue
    if isinstance(data, dict):
        assert seeds.isdisjoint({s.get("seed") for s in data.get("clips", []) if isinstance(s, dict)})
base = json.loads((OLD/"compact-confirm/design.json").read_text())
base.update(clips=clips, frame_ids=list(range(37, 50))+list(range(97, 110)))
base.pop("looks", None)
content = json.dumps(base, indent=1)+"\n"
path = HERE/"design.json"
assert not path.exists() or path.read_text()==content
path.write_text(content)
