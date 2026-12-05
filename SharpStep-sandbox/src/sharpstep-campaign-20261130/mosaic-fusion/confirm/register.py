from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parents[2]
old=RUNS/"sharpstep-campaign-20261128"
source=(old/"specialist-confirm/register.py").read_text()
body=source[source.index("profiles ="):source.index("assert not {c[")]
for original,replacement in (("range(1800)","range(45)"),("94470001","99213001"),("specialist-native","mosaic-confirm-native")):
    assert body.count(original)==1
    body=body.replace(original,replacement)
scope={"np":np}
exec(compile(body,"balanced_go2_assignments","exec"),scope)
cohort=scope["clips"]
seeds={s["seed"] for s in cohort}
for p in RUNS.rglob("design.json"):
    if HERE in p.parents:
        continue
    try:
        other=json.loads(p.read_text())
    except (ValueError,UnicodeError):
        continue
    if isinstance(other,dict):
        assert seeds.isdisjoint(s.get("seed") for s in other.get("clips",[]) if isinstance(s,dict)),p
design=json.loads((HERE.parents[1]/"causal-frame-fusion/independent/design.json").read_text())
design["clips"]=cohort
target=HERE/"design.json"
content=json.dumps(design,indent=1)+"\n"
assert not target.exists() or target.read_text()==content
target.write_text(content)
