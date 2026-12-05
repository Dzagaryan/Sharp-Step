"""Decompose paired image EPE and geometric warp error under two shared aligners."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
clips=("01","02","03")


def route(windows,arm,band):
    v=[w["scores"][arm] for w in windows]
    n=sum(x[band]["n"] for x in v)
    return dict(n=n,epe=sum(x[band]["error_sum"] for x in v)/n if n else None,
                retention=sum(x[band]["retained"] for x in v)/n if n else None,
                psnr_full=float(np.mean([x["psnr_full"] for x in v])),
                psnr_crop=float(np.mean([x["psnr_db"] for x in v])))


def effects(values,method):
    def get(p,z):return values[f"{p}_{z}_{method}"]["epe"]
    a,b,c,d=get("causal","plane"),get("true","plane"),get("causal","true"),get("true","true")
    return dict(pose_if_plane=a-b,pose_if_true_depth=c-d,depth_if_causal_pose=a-c,
                depth_if_true_pose=b-d,interaction=b+c-a-d,
                pose_shapley=.5*(a-b+c-d),depth_shapley=.5*(a-c+b-d),total=a-d)


def summarize(rows,band,start=None):
    arms=rows[0]["windows"][0]["scores"].keys()
    per={r["clip"]:{k:route([w for w in r["windows"] if start is None or w["start"]==start],k,band) for k in arms} for r in rows}
    means={k:{q:float(np.mean([v[k][q] for v in per.values() if v[k][q] is not None])) if any(v[k][q] is not None for v in per.values()) else None for q in ("epe","retention","psnr_full","psnr_crop")} for k in arms}
    ns={c:x["photon"]["n"] for c,x in per.items()}
    fact={method:effects(means,method) for method in ("direct","flow")} if any(ns.values()) else {}
    return dict(means=means,pairs=per,near_support=ns,factorial=fact)


def main():
    records=[json.loads((HERE/f"localization-{c}.json").read_text()) for c in clips]
    all_band={k:summarize(records,k) for k in ("all","lt065","ge065")}
    windows={str(k):summarize(records,"all",k) for k in (0,12,24)}
    errors={}
    for c in clips:
        with np.load(HERE/f"localization-map-error-{c}.npz") as z:
            for k in z.files:errors.setdefault(k,[]).append(z[k])
    summaries={}
    for k,parts in errors.items():
        x=np.concatenate(parts);summaries[k]=dict(n=len(x),median_px=float(np.median(x)),p90_px=float(np.quantile(x,.9)),mean_px=float(x.mean()))
    a=all_band["all"]["means"];get=lambda k:a[k]["epe"]
    sh=all_band["all"]["factorial"]["direct"]
    bridge={
       "original_C_to_same_geometry_shared_mask":get("C")-get("causal_plane_flow"),
       "remove_RGB_residual_with_C_plane":get("causal_plane_flow")-get("causal_plane_direct"),
       "recover_true_pose_average_over_depth":sh["pose_shapley"],
       "recover_true_depth_average_over_pose":sh["depth_shapley"],
       "shared_mask_to_original_oracle_z_visibility":get("true_true_direct")-get("oracle2"),
    }
    bridge["sum"]=sum(bridge.values());bridge["observed"]=get("C")-get("oracle2")
    assert abs(bridge["sum"]-bridge["observed"])<1e-10
    old=json.loads((HERE/"stage2-results.json").read_text())["2"]
    anchors={k:abs(get(k)-old["means"][k]["epe_px192"]) for k in ("C","oracle2","rgb_flow","photon")}
    assert max(anchors.values())<1e-7,anchors
    result=dict(bridged_C_to_oracle=bridge,native_warp_errors=summaries,bands=all_band,window_groups=windows,anchor_epe_abs_difference=anchors)
    (HERE/"localization-result.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print("bridge",bridge)
    print("factorial",all_band["all"]["factorial"])
    print("margins",[(k,round(v["epe"],5),round(v["psnr_full"],3),round(v["retention"],4)) for k,v in a.items()])
    print("strata",[(k,all_band[k]["near_support"],all_band[k]["factorial"]) for k in ("lt065","ge065")])
    print("flows",[(k,round(v["median_px"],3),round(v["p90_px"],3)) for k,v in summaries.items() if k.endswith("_1")])


if __name__=="__main__":main()
