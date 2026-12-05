"""Assign all independent seeds and finished motor experiments before observing images."""
from pathlib import Path
import random
import json
ROOT = Path(__file__).resolve().parent
original=json.loads((ROOT.parent/"north-star-window-live-v1/design.json").read_text())
anchor=original["clips"][1].copy()
poses=random.Random(318266481)
clips=[anchor]
jobs=[(anchor["clip_id"],"right")]
for i in range(8):
    speed=(.34,.42,.50,.58)[i%4]
    frame=(53,55,57,54,56,54,55,57)[i]
    fraction=(.25,.5,.75,1.,.5,.75,.25,1.)[i]
    signal=(frame+.5)/30+.004-fraction*.008
    spec=dict(anchor,clip_id=f"edge-confirm-{i+1:02d}",seed=186401211+127*i,scene_seed=184223591+173*i,
        initial_pose=dict(x=-1.66+poses.uniform(-.035,.035),y=poses.uniform(-.035,.035),yaw=poses.uniform(-.045,.045)),
        speed=speed,signal_s=signal,phase_fraction_gs8=fraction,
        trajectory_group_id=f"edge-confirm-{i+1:02d}",split="edge-confirmatory-independent",signal_frame=frame,
        command_waypoints=[[-2.,0.,0.,0.],[-1.7,0.,0.,0.],[-.85,speed,0.,0.],[3.48,speed,0.,0.]])
    clips.append(spec)
    jobs.append((spec["clip_id"],("left" if i in (3,5) else "right")))
order=[(*job,a,k) for job in jobs for a in ("S","E") for k in ("stop","go")]
cal=[(*job,h) for job in jobs[1:] for h in original["calibration_doses_ms"]]
random.Random(2489087).shuffle(order)
random.Random(2489088).shuffle(cal)
design=dict(original,arms=["S","E"],clips=clips,assignments=jobs,order=order,calibration=cal,
        development_anchor=anchor["clip_id"])
(ROOT/"design.json").write_text(json.dumps(design,indent=2)+"\n")
