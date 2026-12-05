import json
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parent
rng=random.Random(57493012)
clips=[]
for j in range(3):
    seqs={}
    for mode in ('A','B'):
        while True:
            values=[-1]*4+[0]*4+[1]*4
            rng.shuffle(values)
            if all(a!=b for a,b in zip(values,values[1:])) and (mode=='A' or values[0]!=seqs['A'][0]):break
        seqs[mode]=values
    seqs['Z']=[0]*12
    clips.append(dict(clip_id=f'dense-{j+1:02}',seed=rng.randrange(100000000,900000000),scene_seed=rng.randrange(100000000,900000000),
                  split='dense-native-development',surface='flat',initial_pose=dict(x=rng.uniform(-1.82,-1.68),y=rng.uniform(-.04,.04),yaw=rng.uniform(-.03,.03)),
                  profile='Forward locomotion at .38 m/s and prospectively balanced twelve yaw command intervals',
                  command_waypoints=[[-2.,0.,0.,0.],[-1.70,0.,0.,0.],[-.70,.38,0.,0.],[4.8,.38,0.,0.]],signs=seqs))
order=[[s['clip_id'],k] for s in clips for k in ('A','B','Z')];rng.shuffle(order)
d=dict(duration_s=4.8,warmup_s=2.,sample_hz=200,control_hz=50,fps=30,frames=144,subframes=24,
       observer_transport_ms=0,camera_offset_m=[.15,0,.15],light_electrons_at_8ms=1000,modeled_imu_hz=10,
       per_axis_yaw=.85,first_start_tick=12,block_ticks=18,lead_ticks=3,native_observer_lead_wait_s=.005,
       scene='north-star-collider-scene-dev-v1; green LampWorld for optical replay',clips=clips,order=order)
(ROOT/'design.json').write_text(json.dumps(d,indent=2)+'\n')
