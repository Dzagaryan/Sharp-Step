"""Bound whole-frame improvement available to a method that only repairs true floor pixels."""
import csv
from collections import defaultdict
import numpy as np
from ground_restore import RAY
from study_data import HERE, write_rows

ROOT=HERE/"ground-regions"
PLANE=HERE/"ground-plane"


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def budget(models, counts):
    keys=sorted(counts)
    families=sorted({k[0] for k in keys})
    groups=[[i for i,k in enumerate(keys) if k[0]==f] for f in families]
    draws=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
    if len(keys)!=1155 or len(families)!=6 or any(set(m)!=set(keys) for m in models.values()):
        raise ValueError("Missing or repeated strong validation frames")
    result=[]
    for name,model in models.items():
        numbers=np.array([model[k] for k in keys])
        areas=np.array([counts[k]/(384*216) for k in keys])
        if not np.isfinite(numbers).all() or np.any(numbers<0):
            raise ValueError(name)
        regional=np.stack((areas*numbers[:,0],(1-areas)*numbers[:,1]),axis=1)
        np.testing.assert_allclose(regional.sum(1),numbers[:,2],rtol=0,atol=2e-6)
        family_risk=np.array([regional[i].mean(0) for i in groups])
        total=family_risk.sum(1);mse=total.mean()
        for col,region in enumerate(("floor","elsewhere")):
            area=areas if col==0 else 1-areas
            partition=family_risk[:,col]
            dist=100*partition[draws].mean(1)/total[draws].mean(1)
            lo,hi=np.quantile(dist,[.025,.975])
            share=100*partition.mean()/mse
            result.append(dict(baseline=name,region=region,frames=len(keys),routes=len({k[1] for k in keys}),families=len(families),
                               frames_with_region=int((area>0).sum()),area_percent=100*np.mean([area[i].mean() for i in groups]),
                               full_mse=mse,mse_if_perfect_in_region=mse-partition.mean(),upper_bound_gain_percent=share,low=lo,high=hi,
                               share_of_regional_error_to_remove_for_30_percent=3000/share))
    return result


def frozen_predictions():
    entries=read_rows(PLANE/"development_validation/frames.csv")
    inputs=read_rows(PLANE/"restored-frames.csv")
    with np.load(PLANE/"development_validation/data.npz") as data:
        truth=data["targets"]
    depth={}
    counts={}
    for record,plane in zip(entries,truth,strict=True):
        if not int(record["strong"]):continue
        family,route,j=record["family"],record["route"],int(record["frame"])
        if route not in depth:depth[route]=np.load(HERE/"geometry-labels"/(route+".npy"),mmap_mode="r")
        z=depth[route][j].astype("f4")
        inv=RAY[::2,::2]@plane
        actual=np.divide(1.,z,out=np.zeros_like(z),where=np.isfinite(z)&(z>.05))
        visible=(inv>0)&(actual>0)&(np.abs(inv-actual)<.0008*np.maximum(1,actual))
        if visible[::2,::2].sum()!=int(record["floor_pixels"]):raise ValueError((route,j))
        counts[family,route,j]=4*int(visible.sum())
    models=defaultdict(dict)
    for r in inputs:
        if (r["arm"],r["regime"]) not in (("rgb","native"),("path_standard","native"),("full","fixed")):continue
        k=r["family"],r["route"],int(r["frame"])
        if k in models[r["arm"]]:raise ValueError(k)
        models[r["arm"]][k]=[float(r[field] or 0.) for field in ("mse_floor","mse_other","mse")]
    out=budget(models,counts)
    write_rows(ROOT/"fixed-error-budget.csv",out)
    return counts


def learned_predictions(counts):
    paths=sorted((ROOT/"routes").glob("*.csv"))
    if len(paths)!=12:return
    models=defaultdict(dict)
    for p in paths:
        for r in read_rows(p):
            k=r["family"],r["route"],int(r["frame"])
            if int(r["floor_pixels"])!=counts[k]:raise ValueError(("Visibility disagreement",k))
            on=counts[k];off=int(r["pixel_count"])-on
            if k in models[r["condition"]]:raise ValueError(k)
            models[r["condition"]][k]=(float(r["sse_floor"])/(3*on) if on else 0.,
                                      float(r["sse_elsewhere"])/(3*off) if off else 0.,float(r["mse"]))
    write_rows(ROOT/"learned-error-budget.csv",budget(models,counts))


if __name__=="__main__":
    learned_predictions(frozen_predictions())
