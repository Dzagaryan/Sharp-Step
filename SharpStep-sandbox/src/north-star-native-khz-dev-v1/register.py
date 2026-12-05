import json,random
from pathlib import Path
root=Path(__file__).resolve().parent
rng=random.Random(826571)
clips=[]
for i in range(1,3):
    clips.append(dict(clip_id=f'khz-{i:02}',seed=rng.randrange(100000,900000000),scene_seed=rng.randrange(100000,900000000),
                      split='native-khz-development',surface='flat',initial_pose=dict(x=rng.uniform(-1.9,-1.78),y=rng.uniform(-.02,.02),yaw=rng.uniform(-.02,.02)),
                      profile='Forward 0.28m/s, two prospective yaw pulses, native 1kHz',
                      command_waypoints=[[-2.,0,0,0],[-1.7,0,0,0],[-.7,.28,0,0],[2.8,.28,0,0]],
                      signs={'L':[1,0,1,0],'R':[-1,0,-1,0],'Z':[0,0,0,0]}))
jobs=[[s['clip_id'],arm] for s in clips for arm in ['L','R','Z']];rng.shuffle(jobs)
d=dict(duration_s=2.8,warmup_s=2.,sample_hz=1000,control_hz=50,observer_transport_ms=0,camera_offset_m=[.15,0,.15],
       frames=84,fps=30,subframes=24,light_electrons_at_8ms=1000,first_start_tick=40,block_ticks=22,lead_ticks=3,per_axis_yaw=.8,clips=clips,assignments=jobs)
(root/'design.json').write_text(json.dumps(d,indent=2)+'\n')
