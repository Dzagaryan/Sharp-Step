import json,random
from pathlib import Path
r=Path(__file__).resolve().parent
g=random.Random(550247)
clips=[]
for suffix,probe in ((1,25),(2,31)):
    clips.append(dict(clip_id=f'servo-cue-{suffix:02}',probe=probe,seed=g.randrange(1000000,800000000),scene_seed=g.randrange(1000000,800000000),
        split='visual-deadline-dev',surface='flat',profile='Visual target instruction from physical material',
        initial_pose=dict(x=g.uniform(-.12,-.05),y=g.uniform(-.035,.035),yaw=g.uniform(-.025,.025)),command_waypoints=[[-2,0,0,0],[-1.6,0,0,0],[-.4,.12,0,0],[1.6,.12,0,0]]))
objects=[]
for i,(tag,y) in enumerate((('left',.34),('center',-.42),('right',-1.18))):
    objects.append(dict(id=i+3,name='cue_'+tag,min_m=[3.,y-.13,.28],max_m=[3.1,y+.13,.96]))
assign=[[c['clip_id'],s,n,a] for c in clips for s in ('L','R') for n in (1,4) for a in ('base','lag1','lag2','omit')]+[[c['clip_id'],'Z',0,'base'] for c in clips]
g.shuffle(assign)
d=dict(duration_s=1.6,warmup_s=2.,sample_hz=200,control_hz=50,observer_transport_ms=0,camera_offset_m=[.15,0,.15],frames=48,fps=30,subframes=24,per_8ms_electrons=1000,
       objects=objects,neutral_rgb=[32,184,196],active_rgb=[230,140,30],clips=clips,assignments=assign)
(r/'design.json').write_text(json.dumps(d,indent=2)+'\n')
