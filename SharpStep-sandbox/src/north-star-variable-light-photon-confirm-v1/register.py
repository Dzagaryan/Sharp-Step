from pathlib import Path
import json,random
R=Path(__file__).resolve().parent
d=json.loads((R.parent/"north-star-light-switch-post-live-v1/design.json").read_text());rng=random.Random(287265173)
n=12
pairs=[(turn,before,5050-before) for turn in ("left","right") for before in (50,5000)]*3
speeds=[.34,.42,.50,.58]*3;frames=[52,53,54,55,56,57]*2;phase=list(range(n));switch_frames=[30,34,38,42,46,48,62,64,66,68,72,74]
offsets=[-.0028,-.0022,-.0017,-.0013,-.0008,-.0004,.0004,.0008,.0013,.0017,.0022,.0028]
for x in (pairs,speeds,frames,phase,switch_frames,offsets):rng.shuffle(x)
clips=[];assign=[];seeds=set()
for f in R.parent.glob("north-star-*/design.json"):
 try:
  w=json.loads(f.read_text())
  for clip in w.get("clips",[]):
   if isinstance(clip,dict):seeds.update(v for k,v in clip.items() if k in ("seed","scene_seed") and isinstance(v,int))
 except (AttributeError,ValueError):pass
def fresh():
 while True:
  v=rng.randrange(1,2**30)
  if v not in seeds:seeds.add(v);return v
for i,((turn,pre,post),speed,fr,ph,sw,off) in enumerate(zip(pairs,speeds,frames,phase,switch_frames,offsets,strict=True)):
 name=f"photon-switch-confirm-{i+1:02d}";phase_ms=1000/30*((ph+.5)/n-.5);ev=(fr+.5)/30+phase_ms/1000
 clips.append(dict(clip_id=name,seed=fresh(),scene_seed=fresh(),surface="flat",split="prospective-photon-switch-confirmation",
   trajectory_group_id=name,speed=speed,signal_s=ev,nominal_cue_frame=fr,cue_offset_from_zero_phase_ms=phase_ms,phase_bin=ph,
   initial_pose=dict(x=-1.66+rng.uniform(-.04,.04),y=rng.uniform(-.04,.04),yaw=rng.uniform(-.05,.05)),
   profile="Commanded turn with independent external STOP and a separate illumination transition.",
   command_waypoints=[[-2.,0.,0.,0.],[-1.7,0.,0.,0.],[-.85,speed,0.,0.],[3.48,speed,0.,0.]],
   light_before=pre,light_after=post,light_switch_s=(sw+.5)/30-.006+off,light_switch_frame=sw,offset_from_optical_center_s=off))
 assign.append([name,turn])
arms=["R8","F8","L"]
timing_rng=random.Random(65184391)
blocks=[[[n,b,a,k] for a in arms] for n,b in assign for k in ("stop","go")]
for v in blocks:timing_rng.shuffle(v)
timing_rng.shuffle(blocks)
cal=[[*row,dose] for row in assign for dose in d["calibration_doses_ms"]];timing_rng.shuffle(cal)
d.update(clips=clips,assignments=assign,arms=arms,conditions={k:dict(exposure=None if k=="L" else 8,policy=k,post="RAW" if k=="R8" else "adaptive-Photon") for k in arms},
   camera_phase_s={k:-.006 for k in arms},order=sum(blocks,[]),calibration=cal,controls_without_observer=["R8","F8"],
   calibration_source=R.name,contrast=[["R8","F8"],["F8","L"]],primary_contrast=["R8","F8"],paired_raw_arms=[],
   alpha=.05,primary_gates=12,bootstrap_n=100000,bootstrap_seed=88936123,margin_epe=.020,margin_retention=.03,
   margin_age_ms=1.,max_age_ms=1000/30,min_psnr_db=0.,practical_psnr_db=.5)
assert len(d["order"])==72 and len(cal)==144
(R/"design.json").write_text(json.dumps(d,indent=2)+"\n")
