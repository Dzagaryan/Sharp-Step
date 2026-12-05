import copy
import itertools
import json
import random
from pathlib import Path

ROOT=Path(__file__).resolve().parent
source=json.loads((ROOT.parent/"north-star-wide-adc-phase-live-dev-v1/design.json").read_text())
d=copy.deepcopy(source)
pilot=copy.deepcopy(next(x for x in source["clips"] if x["clip_id"]=="anticipate-04"))
seeds={"physics":87542576,"world":67085754,"timing":40568217,"order":404188531}
state=random.Random(seeds["physics"]);world=random.Random(seeds["world"])
timing=random.Random(seeds["timing"]);order=random.Random(seeds["order"])
phase_offsets=[-1,0,0,1]
timing.shuffle(phase_offsets)
clips=[]
for j in range(4):
    prior=source["clips"][j%2]
    rngseed=world.randrange(2**31);s=random.Random(rngseed)
    landmark=timing.randrange(22,39);cue_tick=round((landmark+.5)*200/30)+phase_offsets[j]
    clips.append(dict(copy.deepcopy(prior),clip_id=f"mix-native-{j+1:02d}",
        seed=state.randrange(10000,900000000),scene_seed=state.randrange(10000,900000000),
        initial_pose=dict(x=state.uniform(-.12,-.05),y=state.uniform(-.035,.035),yaw=state.uniform(-.025,.025)),
        world_seed=rngseed,offsets=[0.]+[s.uniform(-.48,.48) for _ in range(4)],
        cue_frame=landmark,cue_s=cue_tick/200,split="prospective-mixed-decoder-simulation",probe=-1))
arms=["P0","M0"];levels=["red","green","none"]
pilot_rows=[[pilot["clip_id"],"red",a] for a in arms]
jobs=[list(row) for row in itertools.product([c["clip_id"] for c in clips],levels,arms)]
order.shuffle(jobs)
d.update(clips=[pilot,*clips],arms=arms,pilot=pilot_rows,main_order=jobs,assignments=pilot_rows+jobs,
         phases_s={"0":0.},materials=dict(d["materials"],none=d["materials"]["before"]),rng_seeds=seeds,
         analysis="Срок до правильного действия, ошибочные действия, полная шкала возраста.")
(ROOT/"design.json").write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
