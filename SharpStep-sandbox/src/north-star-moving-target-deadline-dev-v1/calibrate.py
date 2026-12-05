import json
from pathlib import Path
root=Path(__file__).resolve().parent
src=json.loads((root.parent/'north-star-visual-correction-deadline-dev-v1/design.json').read_text())['clips'][1]
route=dict(src,clip_id='moving-calibration',seed=src['seed'],scene_seed=src['scene_seed'],probe=25,offsets=[0.,.42,-.46,.35,-.21],profile='Moving material target, prior development start')
route['command_waypoints']=[[-2.,0,0,0],[-1.6,0,0,0],[-.4,.12,0,0],[2.4,.12,0,0]]
protocol=dict(duration_s=2.4,warmup_s=2.,sample_hz=200,control_hz=50,observer_transport_ms=0,camera_offset_m=[.15,0,.15],
          frames=72,fps=30,subframes=24,light=1000,anchor=[2.75,-.50,.62],size=[.12,.32,.54],knot_s=.6,amplitude=.48,target_rgb=[230,140,30],
          clips=[route],assignments=[[route['clip_id'],a] for a in ('base','blind','static')])
(root/'calibration-design.json').write_text(json.dumps(protocol,indent=2)+'\n')
