from pathlib import Path
import json,random
R=Path(__file__).resolve().parent
d=json.loads((R.parent/"north-star-chroma-exact-confirm-v1/design.json").read_text())
d["assignments"]=[v for v in d["assignments"] if v[0] in ("chroma-confirm-01","chroma-confirm-08")]
d["clips"]=[v for v in d["clips"] if any(v["clip_id"]==row[0] for row in d["assignments"])]
conditions={pol+str(light):dict(exposure=8 if pol=="F8_" else 20 if pol=="F20_" else None,policy=pol[:-1],electrons=light) for light in (50,5000) for pol in ("F8_","F20_","L_")}
d.update(conditions=conditions,arms=list(conditions),camera_phase_s={k:-.006 for k in conditions},
    calibration_source="north-star-chroma-exact-confirm-v1",calibration=[v for v in d["calibration"] if any(s[0]==v[0] for s in d["assignments"])],
    model_source="north-star-observed-light-pre-v1")
blocks=[(a,b,k,l) for a,b in d["assignments"] for k in ("stop","go") for l in (50,5000)]
rng=random.Random(20570923);rng.shuffle(blocks);order=[]
for a,b,k,l in blocks:
    arms=[v for v,i in conditions.items() if i["electrons"]==l]
    rng.shuffle(arms);order.extend([[a,b,arm,k] for arm in arms])
d["order"]=order
for k in ("timing_blocks","post","raw_arms","contrasts","adaptive","exposure_ms","directed_tests","bootstrap_n","bootstrap_seed","alpha","max_age_loss_ms","min_quality_db","quality_target_db","operator_sha","implementation_sha"):d.pop(k,None)
(R/"design.json").write_text(json.dumps(d,indent=2)+"\n")
