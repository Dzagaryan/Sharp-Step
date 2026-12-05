"""Fixed prospective speed, yaw, light phase and clock interventions."""
import json, random
from pathlib import Path
HERE=Path(__file__).resolve().parent
arms=("F2","F8","S","C","R2","R8")
branches={"left":.85,"right":-.85,"straight":0.}
clips=[]
for i,(speed,frac) in enumerate(((.18,4/24),(.42,12/24),(.68,1.)),1):
    c=55.5/30
    t=c+.004-frac*.008 if frac<1 else c-.010
    clips.append(dict(clip_id=f"window-{i:02d}", seed=174503771+47*i,scene_seed=175631211+71*i,
        surface="flat",split="prospective-window-system-development",initial_pose=dict(x=-1.66+.012*(i-2),y=.008*(i-2),yaw=.007*(2-i)),
        trajectory_group_id=f"window-{i:02d}",profile="Constant forward motion, announced yaw followed by an independent light",
        speed=speed,signal_s=t,phase_fraction_gs8=frac,command_waypoints=[[-2.,0.,0.,0.],[-1.7,0.,0.,0.],[-.85,speed,0.,0.],[3.48,speed,0.,0.]]))
order=[(r["clip_id"],b,a,"stop") for r in clips for b in branches for a in arms]
order += [(r["clip_id"],"straight",a,"go") for r in clips for a in ("S","C")]
random.Random(5166291).shuffle(order)
doses=list(range(0,201,20))+["omit"]
calib=[(r["clip_id"],b,h) for r in clips for b in branches for h in doses]
random.Random(5166292).shuffle(calib)
rules=dict(duration_s=3.48,warmup_s=2.,sample_hz=200,control_hz=50,observer_transport_ms=0,
  camera_offset_m=[.15,0.,.15],camera_frames=102,frames=102,fps=30,subframes=24,light_electrons_at_8ms=1000,grace_ms=3.,
  speed_m_s=.68,tolerance_m=.05,horizon_s=1.4,arms=arms,branches=branches,clips=clips,order=order,calibration=calib,
  scored_frames=list(range(36,48)),calibration_doses_ms=doses)
(HERE/"design.json").write_text(json.dumps(rules,indent=2)+"\n")
