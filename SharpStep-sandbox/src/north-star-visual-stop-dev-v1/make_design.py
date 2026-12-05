"""Fix native time, previously unused seeds, physical catch states and dose allocation."""
from pathlib import Path
import json
import random

HERE=Path(__file__).resolve().parent
cases=[]
for index,(seed,x,y,yaw,t) in enumerate([(16479031,-1.72,-.025,.012,42.5/30-.001),(16479067,-1.70,.006,-.008,42.5/30+.002),(16479093,-1.68,.021,.004,1.400)],1):
    clip=f'stop-{index:02d}'
    cases.append(dict(clip_id=clip,seed=seed,scene_seed=seed+1000000,surface='flat',split='new-visual-stop-development',initial_pose=dict(x=x,y=y,yaw=yaw),
        trajectory_group_id=clip,profile='Straight walk at 0.68 m/s and optional external visual stop during flight of 30 Hz camera.',
        signal_s=t,command_waypoints=[[-2.,0.,0.,0.],[-1.7,0.,0.,0.],[-.85,.68,0.,0.],[3.4,.68,0.,0.]]))
arms={'d0':0,'d20':20,'d60':60,'d100':100,'d200':200,'skip':None,'go':0}
order=[(c['clip_id'],k) for c in cases for k in arms]
random.Random(331078).shuffle(order)
doc=dict(duration_s=3.4,warmup_s=2.,sample_hz=200,control_hz=50,observer_transport_ms=0,
    camera_offset_m=[.15,0.,.15],camera_frames=102,fps=30,exposure_ms=8,subframes=24,light_electrons_at_8ms=1000,
    speed_m_s=.68,tolerance_m=.05,horizon_s=1.4,doses_ms=arms,order=order,clips=cases)
(HERE/'design.json').write_text(json.dumps(doc,indent=2)+'\n')
