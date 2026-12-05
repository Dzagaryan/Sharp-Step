import json
import random
from pathlib import Path
from math import atan, degrees

root=Path(__file__).resolve().parent
old=root.parent/'north-star-moving-target-deadline-dev-v1'
d=json.loads((old/'design.json').read_text())
jobs=[[c['clip_id'],'base'] for c in d['clips']]
random.Random(4950167).shuffle(jobs)
d.update(assignments=jobs, new_experiment='one 0.8x rectilinear focal length, same angular reference and frozen feedback',
         original_fx_px=276.,wide_fx_px=220.8,cx_px=191.5,cy_px=107.5,old_reference_u=250.,angular_reference_tangent=(250.-191.5)/276.,
         wide_reference_u=191.5+.8*(250.-191.5),original_hfov_deg=degrees(2*atan(192/276)),wide_hfov_deg=degrees(2*atan(192/220.8)),
         qual_area_px=25,qual_error_px=20.,same_angle_error_wide_px=16.,n_primary=60,
         source_motion='north-star-moving-target-deadline-dev-v1',fov_decision='fixed round 0.8x optical zoom; no grid search',
         verification_repeats=[['moving-01','base']])
(root/'design.json').write_text(json.dumps(d,indent=2)+'\n')
