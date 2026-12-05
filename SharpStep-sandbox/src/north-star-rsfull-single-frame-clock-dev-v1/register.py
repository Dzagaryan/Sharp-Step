import copy,itertools,json,random
from pathlib import Path

R=Path(__file__).resolve().parent
d=json.loads((R.parent/"north-star-native-full-proprioception-dev-v1/design.json").read_text())
old=d["clips"];state=random.Random(713691773);motion=random.Random(537446087)
uniform=random.Random(382750271);order=random.Random(722830781)
clips=[dict(copy.deepcopy(s),cohort="archived_RSfull") for s in old]
for j in range(2):
    src=copy.deepcopy(old[j]);world_seed=motion.randrange(2**31);w=random.Random(world_seed)
    src.update(clip_id=f"clock-full-{j+1:02}",cohort="new",seed=state.randrange(10000,900000000),
        scene_seed=state.randrange(10000,900000000),initial_pose=dict(x=state.uniform(-.12,-.05),y=state.uniform(-.035,.035),yaw=state.uniform(-.025,.025)),
        world_seed=world_seed,offsets=[0.]+[w.uniform(-.48,.48) for _ in range(4)],split="new-full-clock")
    clips.append(src)
for s in clips:s["uniform_frame"]=uniform.randrange(60)
new=[[s["clip_id"],"anchor"] for s in clips if s["cohort"]=="new"]
clones=[[s["clip_id"],"clone"] for s in clips]
branches=[list(z) for z in itertools.product([s["clip_id"] for s in clips],["e1","e2","eX","pc","u1","u2","uX"])]
order.shuffle(branches)
d.update(clips=clips,anchors=new,clones=clones,branches=branches,assignments=new+clones+branches,
         rng_seeds=dict(state=713691773,world=537446087,uniform=382750271,order=722830781))
(R/"design.json").write_text(json.dumps(d,indent=2)+"\n")
