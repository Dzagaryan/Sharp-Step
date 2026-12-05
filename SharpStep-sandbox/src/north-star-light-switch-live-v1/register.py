from pathlib import Path
import json,random
root=Path(__file__).resolve().parent
prev=root.parent/"north-star-observed-light-live-dev-v1"
d=json.loads((prev/"design.json").read_text());rng=random.Random(512827421)
starts=[("left",50,5000),("left",5000,50),("right",50,5000),("right",5000,50)]
speeds=[.34,.42,.50,.58];events=[52,54,55,57];phases=list(range(4));switch_frames=[31,43,62,72];offsets=[-.002,-.001,.001,.002]
for v in (starts,speeds,events,phases,switch_frames,offsets):rng.shuffle(v)
d["assignments"]=[];d["clips"]=[]
for i,((turn,a,b),speed,fr,ph,sw,off) in enumerate(zip(starts,speeds,events,phases,switch_frames,offsets,strict=True)):
    name=f"light-switch-{i+1:02d}";phase_ms=1000/30*((ph+.5)/4-.5);event=(fr+.5)/30+phase_ms/1000
    spec=dict(clip_id=name,seed=rng.randrange(1,2**30),scene_seed=rng.randrange(1,2**30),surface="flat",split="prospective-light-switch",
        trajectory_group_id=name,speed=speed,signal_s=event,nominal_cue_frame=fr,cue_offset_from_zero_phase_ms=phase_ms,phase_bin=ph,
        initial_pose=dict(x=-1.66+rng.uniform(-.04,.04),y=rng.uniform(-.04,.04),yaw=rng.uniform(-.05,.05)),
        profile="Commanded turn and external STOP or GO; one separate illumination transition.",
        command_waypoints=[[-2.,0.,0.,0.],[-1.7,0.,0.,0.],[-.85,speed,0.,0.],[3.48,speed,0.,0.]],
        light_before=a,light_after=b,light_switch_s=(sw+.5)/30-.006+off,light_switch_frame=sw,offset_from_optical_center_s=off)
    d["clips"].append(spec);d["assignments"].append([name,turn])
    assert abs(event-spec["light_switch_s"])>.1
arms=["F8","F20","L"];d["conditions"]={k:dict(exposure={"F8":8,"F20":20,"L":None}[k],policy=k) for k in arms}
blocks=[[ [n,b,arm,kind] for arm in arms ] for n,b in d["assignments"] for kind in ("stop","go")]
for block in blocks:rng.shuffle(block)
rng.shuffle(blocks)
d.update(arms=arms,order=sum(blocks,[]),camera_phase_s={a:-.006 for a in arms},calibration_source=root.name,
        calibration=[[*row,delay] for row in d["assignments"] for delay in d["calibration_doses_ms"]],noise_stream=40175391,
        controls_without_observer=["F8","F20"],switch_primary="actual on-policy acquisition",external_reference_actor="F8")
rng.shuffle(d["calibration"])
prior=[]
for name in ("north-star-chroma-exact-confirm-v1","north-star-acquisition-confirm-v1","north-star-observed-light-live-dev-v1"):
    prior.extend(json.loads((root.parent/name/"design.json").read_text())["clips"])
for k in ("seed","scene_seed"):
    assert len({v[k] for v in d["clips"]})==4 and not {v[k] for v in d["clips"]}&{v[k] for v in prior}
assert len(d["calibration"])==48 and len(d["order"])==24
(root/"design.json").write_text(json.dumps(d,indent=2)+"\n")
