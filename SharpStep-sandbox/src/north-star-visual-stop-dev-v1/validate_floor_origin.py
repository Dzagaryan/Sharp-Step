"""Verify first-hit identity, including a Go2 link hiding a floor probe before ground."""
import re
import numpy as np

def certified_snapshot(scene,snap):
    solids={s['name']:s for s in scene.solids()}
    if len(snap['usd'])!=len(solids) or len(snap['rays'])!=12:return False
    for obj in snap['usd']:
        target=solids[obj['name']]
        if not obj['collision_enabled'] or obj['rigid_body_enabled']:return False
        if np.max(abs(np.r_[obj['usd_min_m'],obj['usd_max_m']]-np.r_[target['min_m'],target['max_m']]))>=.002:return False
    floor_confirmed=0
    for r in snap['rays']:
        if not r['hit']:return False
        name=r['name'];site=r['hit_path'];d=r['distance_m'];e=r['expected_distance_m']
        if np.linalg.norm(np.asarray(r['origin_m'])+d*np.asarray(r['direction'])-r['position_m'])>=.002:return False
        if name!='flat_terrain':
            if site!=scene.prim_path(name)+'/geometry/mesh' or abs(d-e)>=.002:return False
        elif site=='/World/ground/terrain/mesh':
            if abs(d-e)>=.002:return False
            floor_confirmed+=1
        else:
            is_leg=re.search(r'^/World/envs/env_[0-9]+/Robot/(?:[FR][LR]_(?:hip|thigh|calf|foot)|base|trunk)(?:/|$)',site,re.I) is not None
            link=r.get('rigidBody','')
            if not is_leg or not site.startswith(link+'/collisions/') or not link.startswith('/World/envs/') or not 0<=d<e-.002 or list(r['direction'])!=[0,0,-1]:return False
            if d==0 and np.linalg.norm(np.asarray(r['origin_m'])-r['position_m'])>1e-6:return False
    return floor_confirmed>=1
