"""Verify cohort independence, no missing cameras, timing and matched per-input routing."""
import collections
import hashlib
import json
import numpy as np
from study_data import HERE, PREVIOUS, ARMS, save_json
from data import read

def main(cohort="prospective-1"):
    root=HERE/cohort
    routes=read(root/"routes.json")
    old=[r for p in (PREVIOUS/"routes.json",PREVIOUS/"reversal/routes.json",PREVIOUS.parent/"go2-deblur-multimodal-20261204/routes.json") for r in read(p)]
    seeds={r["seed"] for r in routes};scenes={r["scene"] for r in routes}
    assert not seeds.intersection(r["seed"] for r in old)
    assert not scenes.intersection(r["scene"] for r in old)
    motions=set();by=collections.Counter();early=0;later=0
    for r in routes:
        by[r["family"]]+=1;key=r["key"];d=root/"dataset"/key
        with open(r["motion"],"rb") as f: motions.add(hashlib.file_digest(f,"sha256").hexdigest())
        with np.load(d/"features.npz") as f:
            assert f["ids"].tolist()==list(range(8,150))
            assert f["s"].shape==(142,10,50) and f["c"].shape==(142,10,21)
            assert all(np.isfinite(f[k]).all() for k in ("s","c","truth","gyro"))
            assert (f["s"][:,:,[6,31,36,49]]>=-1e-6).all()
        shape=np.load(d/"raw.npy",mmap_mode="r").shape
        assert shape==np.load(d/"sharp.npy",mmap_mode="r").shape==(142,216,384,3)
        with np.load(root/"coldstart"/(key+".npz")) as f:
            assert f["x"].shape==f["y"].shape==(8,216,384,3)
            assert f["s"].shape==(8,10,50)
        early+=8;later+=142
    assert len(motions)==len(routes) and set(by.values())=={2}
    save_json(root/"cohort-check.json",dict(independent_world_seeds=len(seeds),scenes=len(scenes),families=len(by),routes=len(routes),
         distinct_motion_archives=len(motions),early_frames=early,remaining_frames=later,total_frames=early+later,
         no_overlap_with_archived_seeds=True,no_overlap_with_archived_scenes=True))
if __name__=="__main__":main()
