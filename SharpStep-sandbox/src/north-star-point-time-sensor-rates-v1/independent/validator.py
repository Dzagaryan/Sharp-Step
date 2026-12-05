"""Independent channel/time replay. No production predictor or aggregate imports."""
import argparse
from pathlib import Path
import json, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / 'north-star-point-time-native-confirm-v1'
sys.path.insert(0, str(ROOT / 'north-star-affine-native-point-dev-v1'))
from ray import Ray

def read(path):
    return json.loads(path.read_text())

def rotation(v):
    a = np.linalg.norm(v)
    if not a:
        return np.eye(3)
    x, y, z = v / a
    w = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(a) * w + (1.0 - np.cos(a)) * (w @ w)

def proj(method, source, b, e, gyro, cmd, poll):
    gn, gh, gvec = gyro
    cn, ch, cvec = cmd
    ag = np.flatnonzero((gn <= e + 1e-12) & (gh <= poll))
    ac = np.flatnonzero((cn <= e + 1e-12) & (ch < poll))
    grid = cn[ac] if method == 'C' else gn[ag]
    bounds = sorted({b, e, *grid[(grid > b) & (grid < e)]})
    tr = np.zeros(3)
    Q = np.eye(3)
    for lo, hi in zip(bounds, bounds[1:]):
        gi = ag[gn[ag] <= lo + 1e-12]
        ci = ac[cn[ac] <= lo + 1e-12]
        g = np.zeros(3) if not len(gi) else gvec[gi[-1]]
        c = np.zeros(3) if not len(ci) else cvec[ci[-1]]
        if method != 'GI':
            tr += (hi - lo) * (Q @ np.array([float(c[0]), float(c[1]), 0.0]))
        omega = np.array([0.0, 0.0, float(c[2])]) if method == 'C' else g
        Q = Q @ rotation((hi - lo) * np.asarray(omega, dtype=float))
    x, y = source
    f = 220.8
    cx = 191.5
    cy = 107.5
    offset = np.array([0.15, 0.0, 0.15])
    r = np.array([1, (cx - x) / f, (cy - y) / f])
    k = Q.T @ r if method == 'GI' else Q.T @ (2 * r + offset - tr) - offset
    return np.array([cx - f * k[1] / k[0], cy - f * k[2] / k[0]])

def response(method, xy, prev, b, e, gyro, cmd, poll):
    xy = np.asarray(xy, dtype=float)
    if method == 'H':
        return xy
    v = proj(method, xy, b, e, gyro, cmd, poll)
    if prev is not None and method != 'C':
        v += (xy - proj(method, prev, b - 1 / 30, b, gyro, cmd, poll)) * (30 * (e - b))
    return xy + (v - xy) * min(1.0, 8.0 / max(1e-12, np.linalg.norm(v - xy)))

def compact(rows, idx):
    vals = [r[idx] for r in rows]
    return dict(n=len(vals), defined=sum((e is not None for e in vals)), good=sum((e is not None and e <= 1.5 for e in vals)), timely=sum((e is not None and e <= 1.5 and (r['ms'] is not None) and (r['ms'] <= 1000 / 30) for e, r in zip(vals, rows))), penalty=np.mean([8 if e is None else min(e, 8.0) for e in vals]))

def case(c, mode, d):
    path = NATIVE / 'cases' / (c['clip_id'] + '-ready-' + mode)
    ev = read(path / 'events.json')
    frames = ev['frames']
    score = read(NATIVE / 'scores' / (path.name + '.json'))
    srows = score['rows']
    geom = Ray(d, c, path)
    log = ev['acts']
    sel = {a['selected']: a for a in log if a['selected'] is not None}
    with np.load(path / 'delivery.npz') as z:
        gd = tuple((z['gyro_' + k].astype(float) for k in ('native', 'host', 'value')))
        md = tuple((z['command_' + k].astype(float) for k in ('native', 'host', 'value')))
    with np.load(path / 'actors.npz') as z:
        np.testing.assert_allclose(md[0], z['time_s'], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(md[2], z['body_request'])
    with np.load(path / 'physics/trajectory.npz') as z:
        np.testing.assert_array_equal(gd[2], z['imu'][0, :, :3])
        np.testing.assert_allclose(gd[0], z['time_s'], rtol=0, atol=1e-10)
    assert np.all(np.diff(gd[0]) > 0) and np.all(np.diff(gd[1]) > 0) and np.all(np.diff(md[1]) > 0)
    anchor = None
    confs = [('200_0_0', 1, 0, 0), ('10_20_0', 20, 0, 0.02), ('10_20_10', 20, 10, 0.02)] if mode == 'H' else [('200_0_0', 1, 0, 0)]
    rows = {}
    patchrows = {}
    per_frame = {}
    maxxy = 0.0
    nxy = 0
    unsupported = []
    unsupported_strict = []
    prev = None
    prev_id = -2
    for i in range(60):
        a = sel.get(i)
        xy = None if a is None else a['point']['xy']
        b = (i + 0.5) / 30
        truth = None
        patch = False
        if a is not None:
            assert a['point'] == frames[i]['worker']['point'] and frames[i]['worker']['published'] <= a['poll_host'] <= a['issued_host'] <= a['applied_host']
            assert all((md[1][n] >= old['applied_host'] for n, old in enumerate(log)))
            assert not np.any((md[1][a['tick']:] < a['poll_host']) & (md[0][a['tick']:] <= a['sim'] + 1e-12))
            if a['point']['mode'] == 'assigned' and anchor is None:
                anchor = geom.anchor(b, xy)
            if anchor and anchor['qualified'] and anchor.get('exact_valid'):
                exact = geom.at(a['sim'], anchor)
                rt = geom.project(a['sim'], anchor)
                if exact is not None and rt is not None:
                    truth = rt
                    x, y = np.rint(rt).astype(int)
                    if 2 <= x < 382 and 2 <= y < 214:
                        mat = geom.view.ids[y - 2:y + 3, x - 2:x + 3]
                        patch = bool(np.all(mat == anchor['material']))
        rr = srows[i]
        assert rr['frame_id'] == i
        assert (truth is None) == (rr['act_truth'] is None)
        if truth is not None:
            np.testing.assert_allclose(truth, rr['act_truth'], rtol=0, atol=1e-08)
        if truth is None:
            unsupported.append(i)
        if not patch:
            unsupported_strict.append(i)
        for key, step, phase, delay in confs:
            g = tuple((x[phase::step] for x in gd))
            g = (g[0], g[1] + delay, g[2])
            for m in ['H', 'C', 'GI', 'GCI'] if mode == 'H' else [mode]:
                v = None
                if xy is not None:
                    pp = prev if prev_id + 1 == i else None
                    e = a['sim']
                    arrival = a['poll_host']
                    v = response(m, xy, pp, b, e, g, md, arrival)
                    if key == '200_0_0' and m == mode:
                        gap = float(np.max(abs(v - a['control_xy'])))
                        maxxy = max(gap, maxxy)
                        nxy += 1
                    front = (g[1] <= arrival) & (g[0] <= e + 1e-12)
                    issued = (md[1] < arrival) & (md[0] <= e + 1e-12)
                    vt = response(m, xy, pp, b, e, tuple((x[front] for x in g)), tuple((x[issued] for x in md)), arrival)
                    assert np.array_equal(v, vt)
                err = None if truth is None or v is None else float(np.linalg.norm(v - truth))
                name = key + '__' + m
                base = dict(ms=rr['common_ms'], err=err)
                rows.setdefault(name, []).append(base)
                if mode == 'H':
                    per_frame.setdefault(name, []).append(base)
                patchrows.setdefault(name, []).append(dict(ms=rr['common_ms'], err=err if patch else None))
        if a is not None:
            prev_id = i
            prev = xy
    assert maxxy < 1e-08
    return dict(frames=per_frame, profiles={k: compact(a, 'err') for k, a in rows.items()}, extra_motor_patch_same_material_only={k: compact(a, 'err') for k, a in patchrows.items()}, initial_qualified=bool(anchor and anchor['qualified'] and anchor.get('exact_valid')), native_max_abs_widepx=maxxy, native_predictions=nxy, missing_source_or_ray=unsupported, missing_source_ray_or_5x5_material=unsupported_strict)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--open28', action='store_true')
    ap.add_argument('--frames', type=Path, required=True)
    a = ap.parse_args()
    assert a.open28
    d = read(NATIVE / 'design.json')
    assert len(list((NATIVE / 'cases').glob('*/finished.txt'))) == 28
    out = {}
    for c in d['clips']:
        for mode in ('H', 'C', 'GI', 'GCI') if c['clip_id'] in ('time-confirm-01', 'time-confirm-06', 'time-confirm-01-repeat') else ('H',):
            out[c['clip_id'] + '_' + mode] = case(c, mode, d)
    scored = {k: r.pop('frames') for k, r in out.items()}
    a.frames.write_text(json.dumps({k: rows for k, rows in scored.items() if rows}, sort_keys=True, allow_nan=False) + '\n')
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    print(a.out, len(out), max((z['native_max_abs_widepx'] for z in out.values())))
