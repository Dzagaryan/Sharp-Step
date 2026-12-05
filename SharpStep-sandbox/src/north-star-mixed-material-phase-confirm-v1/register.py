import copy
import itertools
import json
import random
from pathlib import Path

R=Path(__file__).resolve().parent
d=json.loads((R.parent/"north-star-wide-adc-phase-live-dev-v1/design.json").read_text())
sources=d["clips"]
seeds={"body":110529473,"trajectory":492077761,"phase":619922759,"sign":89729293,
       "absolute_time":752611821,"lighting":241365007,"order":551120947}
rng={k:random.Random(v) for k,v in seeds.items()}
phases=list(range(20));rng["phase"].shuffle(phases)
signs=["red"]*10+["green"]*10;rng["sign"].shuffle(signs)
lights=[0]*10+[1]*10;rng["lighting"].shuffle(lights)
clips=[];assignments=[]
for j,(phase,sign,light) in enumerate(zip(phases,signs,lights,strict=True)):
    template=copy.deepcopy(sources[light]);world_seed=rng["trajectory"].randrange(2**31)
    world=random.Random(world_seed);s=rng["body"]
    cue_tick=20*rng["absolute_time"].randrange(8,14)+phase
    rid=f"mix-phase-{j+1:02d}"
    center=min(range(72),key=lambda k:abs((k+.5)/30-cue_tick/200))
    clips.append(dict(template,clip_id=rid,seed=s.randrange(10000,900000000),scene_seed=s.randrange(10000,900000000),
        initial_pose=dict(x=s.uniform(-.12,-.05),y=s.uniform(-.035,.035),yaw=s.uniform(-.025,.025)),
        world_seed=world_seed,offsets=[0.]+[world.uniform(-.48,.48) for _ in range(4)],
        cue_frame=center,cue_s=cue_tick/200,phase_tick=phase,assigned_color=sign,
        split="prospective-balanced-20-physical-phases",probe=-1))
    assignments.extend([list(row) for row in itertools.product([rid],[sign,"none"],["P0","M0"])])
rng["order"].shuffle(assignments)
d.update(clips=clips,arms=["P0","M0"],materials=dict(d["materials"],none=d["materials"]["before"]),
         pilot=[],main_order=assignments,assignments=assignments,rng_seeds=seeds,phases_s={"0":0.},
         analysis="20 равноценных фаз, равный вес каждого состояния с его цветом и контролем.")
assert sorted(v["phase_tick"] for v in clips)==list(range(20))
(R/"design.json").write_text(json.dumps(d,indent=2,ensure_ascii=False)+"\n")
