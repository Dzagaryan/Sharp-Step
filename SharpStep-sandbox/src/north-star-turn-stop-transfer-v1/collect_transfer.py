"""Generate the all-phase optical table for each archived physical S8 route."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
OLD = RUNS / 'north-star-turn-stop-optics-v1'
NEW = RUNS / 'north-star-turn-stop-native-v1'
sys.path.insert(0, str(OLD))
from evaluate import FRACTIONS, LampWorld, TileNoise, cache_frame, native_poses, read, save, to_uint8
from render import FX, CX, CY

CENTER = 36.5 / 30
BRANCHES = ('positive', 'negative', 'hold')
cv2.setNumThreads(1)


def geometry(world, path):
    p, r = path([CENTER])
    view = world.view
    brightness = {}
    for state in ('go', 'stop'):
        view.atlas = world.atlas[state]
        view.paint(p[0], r[0])
        rgb = to_uint8(view.linear)
        mask = view.ids == 3
        brightness[state] = dict(mean_dn=float(rgb.mean()), panel_px=int(mask.sum()),
                                 panel_rgb_dn=rgb[mask].mean(axis=0).tolist())
    ys, xs = np.mgrid[8:view.depth.shape[0]:16, 8:view.depth.shape[1]:16]
    depth = view.depth[ys, xs].ravel()
    rays = np.stack((np.ones(xs.size), (CX-xs.ravel())/FX, (CY-ys.ravel())/FX), axis=1)
    good = np.isfinite(depth) & (depth > 0)
    reference = (rays[good] * depth[good, None]) @ r[0].T + p[0]
    values = {}
    for ms in (2, 8):
        pts, rotations = path(CENTER + FRACTIONS * (ms / 1000))
        local = np.einsum('tki,tij->tkj', reference[None] - pts[:, None], rotations)
        assert np.all(local[:, :, 0] > 0)
        pixels = -FX * local[:, :, 1:] / local[:, :, :1]
        diameter = np.zeros(reference.shape[0])
        for i, frame in enumerate(pixels[1:], 1):
            diameter = np.maximum(diameter, np.linalg.norm(frame - pixels[:i], axis=2).max(axis=0))
        values[ms] = dict(median_px=float(np.median(diameter)), p95_px=float(np.quantile(diameter, .95)),
                          path_mm=float(1000*np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()),
                          rotation_deg=float(Rotation.from_matrix(rotations[0].T @ rotations[-1]).magnitude()*180/np.pi),
                          grid_points=int(diameter.size))
    return dict(blur=values, brightness=brightness)


def case_data(clip, branch):
    name = clip['clip_id'] + '-' + branch
    path = native_poses(NEW / 'cases' / (name + '-S8'))
    seed = clip['scene_seed']
    world = LampWorld(seed, 'stop', CENTER)
    noise = TileNoise(seed, 1000, 'serial', pin=False)
    try:
        table = {}
        for ms in (2, 8):
            table[ms], _ = cache_frame(world, noise, path, 36, ms, range(25), hash_pixels=True)
    finally:
        noise.close()
    phase = clip['signal_s']
    state = 'stop' if CENTER >= phase else 'go'
    checks = []
    for arm in ('S2', 'S8', 'C'):
        m = read(NEW / 'image-scores' / (name + '-' + arm + '.json'))
        ms = 8 if arm == 'S8' or (arm == 'C' and branch == 'hold') else 2
        red = int(np.sum(CENTER + FRACTIONS*ms/1000 >= phase))
        assert m['exposure_ms'] == ms and red == m['red_count']
        row = table[ms][red]
        errors = {k: abs(row[k+'_'+state+'_db'] - m['metrics']['restored'][k+'_db_f36']) for k in ('full','crop')}
        raw_ok = row['raw'] == m['raw_frame36_sha']
        processed_ok = row['enhanced'] == m['first_restored_sha']
        checks.append(dict(arm=arm, ms=ms, red=red, psnr_residual_db=errors,
                           raw_sha_match=raw_ok, enhanced_sha_match=processed_ok))
        assert raw_ok and processed_ok and max(errors.values()) < 1e-8, (name, checks[-1])
    oldname = name.replace('turnstop', 'confirm')
    oldcache = read(OLD / 'cases' / (oldname+'.json'))
    oldgeo = geometry(LampWorld(oldcache['seed'], 'stop', CENTER),
                      native_poses(RUNS/'north-star-preview-confirm-v1'/'cases'/oldname))
    return dict(name=name, old_name=oldname, branch=branch, phase=phase, new_table=table, qa=checks,
                geometry={'old':oldgeo, 'new':geometry(world, path)})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('shard', type=int, choices=(0,1))
    args = p.parse_args()
    (HERE/'cases').mkdir(exist_ok=True)
    clips = read(NEW/'design.json')['clips']
    assert len(clips) == 12
    for clip in clips[args.shard::2]:
        for branch in BRANCHES:
            data = case_data(clip, branch)
            save(HERE/'cases'/(data['name']+'.json'), data)
