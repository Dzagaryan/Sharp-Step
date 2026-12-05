"""Assign exactly one deterministic 12-frame window to every pre-existing TRAIN route."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
design = json.loads((RUNS/"go2-gs-corpus-v1/design.json").read_text())
old = json.loads((RUNS/"north-star-preview-finetune-v1/design.json").read_text())
states = {r["clip_id"]:r for r in design["clips"] if r["split"]=="train"}
assert sorted(states)==[f"{i:02d}" for i in range(1,41)]
rows = []
for record in old["cases"]:
    case = record["clip"]
    meta = states[case]
    assert meta["seed"]==record["seed"] and meta["scene_seed"]==record["texture_seed"]
    candidates = sorted(b["start"] for b in record["blocks"] if b["neutral"])
    assert len(candidates)==2
    anchor = candidates[0 if int(case)%2 else 1]
    start = anchor-3
    ids = list(range(start,start+12))
    assert 0<=start and ids[-1]<150
    rows.append(dict(clip=case,split="train",seed=meta["seed"],scene_seed=meta["scene_seed"],surface=meta["surface"],
                     profile=meta["profile"],trajectory_group_id=meta["trajectory_group_id"],previous_starts=candidates,
                     overlap_start=anchor,frame_id=ids,center_s=[(i+.5)/30 for i in ids]))
assert len(rows)==len({r["trajectory_group_id"] for r in rows})==40
(HERE/"design.json").write_text(json.dumps(dict(cases=rows,old_databank="north-star-preview-finetune-v1",fps=30,
    width=384,height=216,subframes=24,exposure_ms=[2,8],full_light_e_at_8ms=1000),indent=2)+"\n")
