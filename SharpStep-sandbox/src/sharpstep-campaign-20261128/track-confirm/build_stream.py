"""Render consecutive observed exposures, sharp references, depth and cut-off motion."""
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
RGB=HERE.parent/"rgb-confirm"
sys.path.insert(0,str(RGB))
from repair import ClearedScene
from capture import quadrature,to_uint8,save_npz
from score import sealed_inputs

STARTS=(24,69,114)
IDS=np.array([i for first in STARTS for i in range(first-1,first+12)])
SPECS=json.loads((RGB/"design.json").read_text())["clips"]


def build(spec):
    c=spec["clip_id"]
    output=HERE/"observations"/f"{c}.npz"
    if output.exists():
        return
    camera=ClearedScene(RGB/"motion"/f"{c}.npz",spec["scene_seed"],True)
    centers=camera.centers[IDS]
    pos,rot=camera.poses(centers)
    ts,weights=quadrature(centers,20,48)
    bank={k:[] for k in ("sharp","raw","noisy","depth")}
    for j,i in enumerate(IDS):
        camera.paint(pos[j],rot[j])
        bank["sharp"].append(to_uint8(camera.linear.astype("f8")))
        bank["depth"].append(camera.depth.copy())
        xyz,ori=camera.poses(ts[j])
        acc=np.zeros_like(camera.linear,dtype="f8")
        for p,r,w in zip(xyz,ori,weights):
            camera.paint(p,r)
            acc+=np.multiply(camera.linear,w,dtype="f8")
        bank["raw"].append(to_uint8(acc))
        rng=np.random.default_rng([921122,spec["seed"],int(i)])
        bank["noisy"].append(to_uint8((rng.poisson(2500*acc)+rng.normal(0,3,acc.shape))/2500))
    arrays={k:np.stack(v) for k,v in bank.items()}
    sealed_inputs.PACKAGE=RGB
    sealed=sealed_inputs.prepare(c)
    assert np.all(sealed["history_valid"][IDS])
    arrays.update(frame_ids=IDS,center_s=centers,cutoff_s=sealed["ready_s"][IDS],xyz=pos,world_R_camera=rot,
                  C_joint=sealed["C_joint"][IDS],S_joint=sealed["S_joint"][IDS])
    np.testing.assert_allclose(arrays["cutoff_s"],centers+.010,rtol=0,atol=1e-12)
    affected=json.loads((RGB/"clearance-repair/affected.json").read_text())
    source=RGB/"clearance-repair" if c in affected else RGB
    with np.load(source/"frames"/f"{c}.npz") as old:
        previous=old["frame_id"]
        _,a,b=np.intersect1d(previous,IDS,return_indices=True)
        assert len(a)>0
        for key,field in (("sharp","sharp"),("raw","raw"),("noisy","raw_noisy")):
            np.testing.assert_array_equal(arrays[key][b],old[field][a])
    save_npz(output,arrays)
    print("rendered",c,flush=True)


if __name__=="__main__":
    for item in SPECS:
        if len(sys.argv)==1 or item["clip_id"] in sys.argv[1:]:
            build(item)
