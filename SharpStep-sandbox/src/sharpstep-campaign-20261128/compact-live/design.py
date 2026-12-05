import json
from pathlib import Path
here = Path(__file__).resolve().parent
design = json.loads((here.parent/'live-prototype/design.json').read_text())
reference = design['clips'][0]
routes = [
    ('flat-A','flat',266701,1266701,'A'),('wave-B','wave',6841202,7841202,'B'),
    ('uneven-A','uneven',55391782,56391782,'A'),('flat-B','flat',6841201,7841201,'B'),
    ('wave-A','wave',55391781,56391781,'A'),('uneven-B','uneven',6841203,7841203,'B')]
design['clips'] = []
for name, surface, seed, scene, route in routes:
    points = reference['command_waypoints'] if route == 'A' else [[-2,0,0,0],[0,0,0,0],[.3,.22,-.05,0],[.75,.22,-.05,0],[1.15,.12,.06,0],[2,.12,.06,0]]
    design['clips'].append(dict(reference,clip_id=name,seed=seed,scene_seed=scene,surface=surface,
                    command_waypoints=points,trajectory_group_id=name,split='compact-live-mechanism'))
design['arms'] = ['Photon','RGB','Gyro']
design['purpose'] = 'Mechanism demonstration of frozen full-frame GS20 restoration in native visual steering'
(here/'design.json').write_text(json.dumps(design,indent=2)+'\n')
orders = [('Photon','RGB','Gyro'),('RGB','Gyro','Photon'),('Gyro','Photon','RGB'),('Gyro','RGB','Photon'),('RGB','Photon','Gyro'),('Photon','Gyro','RGB')]
(here/'order.tsv').write_text(''.join(f'{name}\t{mode}\n' for (name,*_),order in zip(routes,orders) for mode in order))
