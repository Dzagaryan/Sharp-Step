"""Generate two labelled restorations for one identical exposure by commuting local kernels."""
import argparse
from collections import defaultdict
import cv2
import numpy as np
from development_inputs import DevelopmentInputs, roles
from screen import SIDE, configure
from study_data import HERE, motion_maps, save_json, write_rows
from selection import digest
from data import noisy, read

ROOT = HERE / "ambiguous-exposures"
SPLITS = {"train": (2400, 962061), "development_validation": (600, 962062)}
WEIGHTS = np.array([.5, 1, 1, 1, 1, 1, 1, 1, .5]) / 8

def displacement(inverse_maps, x, y):
    center = np.array([x + (SIDE-1)/2, y + (SIDE-1)/2, 1.])
    q = inverse_maps @ center
    return q[..., :2] / q[..., 2:] - center[:2]

def kernel(offsets):
    radius = int(np.ceil(np.max(np.abs(offsets))))
    weights = np.zeros((2*radius+1, 2*radius+1), dtype=np.float64)
    lo = np.floor(offsets).astype(int)
    rx, ry = (offsets-lo).T
    for dy, wy in ((0,1-ry), (1,ry)):
        for dx, wx in ((0,1-rx), (1,rx)):
            mass = WEIGHTS*wx*wy
            keep = mass > 0
            np.add.at(weights, (radius+lo[keep,1]+dy, radius+lo[keep,0]+dx), mass[keep])
    np.testing.assert_allclose(weights.sum(), 1, rtol=0, atol=1e-12)
    return weights, radius

def render(latent, x, y, a, b, seed, pair):
    ka, ra = kernel(a)
    kb, rb = kernel(b)
    halo = ra+rb+1
    height,width = latent.shape[:2]
    # Reflect the real source image at its physical boundary, then cut out enough support for BOTH filters.
    yy = np.arange(y-halo, y+SIDE+halo)
    xx = np.arange(x-halo, x+SIDE+halo)
    def reflect(p, length):
        q = p % (2*(length-1))
        return np.minimum(q, 2*(length-1)-q)
    texture = latent[reflect(yy,height)[:,None],reflect(xx,width)[None,:]].astype("f8")
    def apply(img,k):
        return cv2.filter2D(img,-1,k,borderType=cv2.BORDER_CONSTANT)
    interior = np.s_[halo:halo+SIDE,halo:halo+SIDE]
    sa,sb = apply(texture,kb), apply(texture,ka)
    clean = apply(sa,ka)[interior]
    rev = apply(sb,kb)[interior]
    err = float(np.abs(clean-rev).max())
    if err>1e-8: raise ValueError(f"Exposure orders differ by {err}")
    def quantize(t):
        return np.rint(t[interior]).clip(0,255).astype("u1")
    return noisy(clean/255,seed,pair),quantize(sa),quantize(sb),err

def generate(split):
    dest = ROOT/split
    if (dest/"complete.json").is_file(): return
    dest.mkdir(parents=True,exist_ok=True)
    total,seed = SPLITS[split]
    rng = np.random.default_rng(seed)
    data = DevelopmentInputs(split)
    fam = sorted(roles()[split])
    if len(fam)%3: raise ValueError("Non-disjoint triples")
    keys,hard = defaultdict(list),defaultdict(list)
    for indices,bucket in ((data.new_keys,keys),(data.new_hard,hard)):
        for i,j in indices:bucket[data.routes[i].r["family"]].append((i,j))
    true,working={},{}
    for i in sorted({i for i,j in data.new_keys}):
        true[i] = np.linalg.inv(motion_maps(data.routes[i].truth,False).astype("f8"))
        working[i] = np.linalg.inv(data.paths[i].astype("f8"))
    stores = {name:np.lib.format.open_memmap(dest/(name+".partial.npy"),mode="w+",dtype="u1",shape=(total,SIDE,SIDE,3))
              for name in ("observation","target_a","target_b")}
    frame_ids=[];manifest=[];offsets=[]
    for p in range(total):
        group = p%(len(fam)//3)
        f,g,h = rng.permutation(fam[3*group:3*group+3])
        i,j = hard[f][rng.integers(len(hard[f]))]
        u,v = keys[h][rng.integers(len(keys[h]))]
        x = int(2*rng.integers((384-SIDE)//2+1));y=int(2*rng.integers((216-SIDE)//2+1))
        near = bool((p//(len(fam)//3))%2)
        candidates = [hard[g][k] for k in rng.integers(len(hard[g]),size=32 if near else 1)]
        first = displacement(working[i][j],x,y)
        others = displacement(np.stack([working[n][k] for n,k in candidates]),x,y)
        distance = np.minimum(np.square(others-first).mean((1,2)),np.square(others[:,::-1]-first).mean((1,2)))
        q = int(np.argmin(distance));n,k=candidates[q]
        a,b = displacement(true[i][j],x,y),displacement(true[n][k],x,y)
        observation,sa,sb,err=render(data.routes[u].y[v],x,y,a,b,seed,p)
        for tag,array in zip(stores,(observation,sa,sb)):stores[tag][p]=array
        frame_ids.append((i,j,n,k,u,v,x,y));offsets.append((a,b))
        floor=float(np.square(sa.astype("f8")-sb).mean()/4)
        manifest.append(dict(pair=p,triple=group,motion_a=data.routes[i].r["key"],frame_a=j,motion_b=data.routes[n].r["key"],
                             frame_b=k,texture=data.routes[u].r["key"],frame_texture=v,x=x,y=y,similar_predicted=int(near),
                             predicted_displacement_mse=float(distance[q]),rgb_floor_mse=floor,commutation_max_abs=err))
    for tag,a in stores.items():
        a.flush();(dest/(tag+".partial.npy")).replace(dest/(tag+".npy"))
    np.save(dest/"indices.npy",np.asarray(frame_ids,dtype=np.int32));np.save(dest/"true-offsets.npy",np.stack(offsets))
    write_rows(dest/"pairs.csv",manifest)
    floors=np.array([r["rgb_floor_mse"] for r in manifest])
    report=dict(pairs=total,triples=[fam[i:i+3] for i in range(0,len(fam),3)],seed=seed,
                max_commutation_error=max(r["commutation_max_abs"] for r in manifest),mean_floor_mse=float(floors.mean()),
                zero_contrast=int(np.count_nonzero(floors==0)),manifest=digest(dest/"pairs.csv"),protocol=digest(ROOT/"protocol.txt"))
    save_json(dest/"complete.json",report)
    print(split,report,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split",choices=(*SPLITS,"all"));s=p.parse_args().split
    configure();cv2.setNumThreads(1)
    for name in SPLITS if s=="all" else (s,):generate(name)
