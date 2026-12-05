"""Compare all 25 raster depths to their analytical plane intersections at motor time."""
from pathlib import Path
import sys, json, numpy as np
R = Path(__file__).resolve().parents[2]
n = R / 'north-star-point-time-native-confirm-v1'
sys.path.insert(0, str(R / 'north-star-affine-native-point-dev-v1'))
from ray import Ray

def read(path):
    return json.loads(path.read_text())
d = read(n / 'design.json')
results = {}
for c in d['clips']:
    name = c['clip_id']
    u = n / 'cases' / (name + '-ready-H')
    events = read(u / 'events.json')
    v = read(n / 'scores' / (u.name + '.json'))
    geom = Ray(d, c, u)
    sel = {a['selected']: a for a in events['acts'] if a['selected'] is not None}
    base = []
    passed = []
    maxerr = 0.0
    for row in v['rows'][:60]:
        xy = row['act_truth']
        i = row['frame_id']
        if xy is None:
            continue
        base.append(i)
        a = v['anchor']
        p, q = geom.paint(sel[i]['sim'])
        x, y = np.rint(xy).astype(int)
        if x < 2 or y < 2 or x > 381 or (y > 213):
            continue
        Y, X = np.mgrid[y - 2:y + 3, x - 2:x + 3]
        ray = np.stack([np.ones_like(X), -(X - geom.cx) / geom.f, -(Y - geom.cy) / geom.f], -1) @ q.T
        axis = a['face_axis']
        depth = (a['face_coord_m'] - p[axis]) / ray[:, :, axis]
        err = np.max(np.abs(depth - geom.view.depth[Y, X]))
        maxerr = max(maxerr, float(err))
        if np.all(geom.view.ids[Y, X] == a['material']) and np.all(depth > 0) and (err < 0.0001):
            passed.append(i)
    results[name] = dict(primary=not c['repeat'], base=len(base), passed=len(passed), failed=sorted(set(base) - set(passed)), max_depth_discrepancy_m=maxerr)
Path(sys.argv[1]).write_text(json.dumps(results, indent=2) + '\n')
print(results)
