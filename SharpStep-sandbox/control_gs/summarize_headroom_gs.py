"""Paired action-relevant and RGB metrics for the predeclared PSF solver."""
import argparse
import json
import numpy as np
from headroom_gs import OUT
from summarize_restoration_gs import aggregate


def block(rows,windows,selection):
    n=selection["shared_iterations"]
    levels={"raw":"raw","sharp":"sharp"}
    levels.update({a:f"{a}_{n}" for a in ("rgb_prior","S","C","oracle_pose","oracle_depth")})
    levels["oracle_train_selected"]=f"oracle_depth_{selection['oracle_iterations']}"
    levels.update({f"{a}_2_updates":f"{a}_2" for a in ("rgb_prior","S","C","oracle_pose","oracle_depth")})
    per_clip={k:{a:aggregate(r,field,windows) for a,field in levels.items()} for k,r in rows.items()}
    summary={}
    for arm in levels:
        vals=[v[arm] for v in per_clip.values()]
        summary[arm]={key: float(np.mean([r[key] for r in vals if r[key] is not None]))
                      for key in ("epe_px192","psnr_db","ssim","retention")}
        summary[arm]["eligible"]=sum(v["eligible"] for v in vals)
        summary[arm]["eligible_trajectories"]=sum(v["eligible"]>0 for v in vals)
    comparisons={}
    for method in levels:
        for base in ("raw","S","C"):
            if method==base:
                continue
            delta={}
            for key,sign in (("epe_px192",-1),("psnr_db",1),("retention",1),("ssim",1)):
                by_surface={}
                for clip,record in rows.items():
                    a,b=per_clip[clip][method][key],per_clip[clip][base][key]
                    if a is not None and b is not None:
                        by_surface.setdefault(record["surface"],[]).append(sign*(a-b))
                rng=np.random.default_rng(94602)
                estimates=np.column_stack([rng.choice(v,(4999,len(v))) for v in by_surface.values()]).mean(1)
                v=np.concatenate(list(by_surface.values()))
                delta[key]=dict(improvement=float(v.mean()),ci95=np.percentile(estimates,[2.5,97.5]).tolist(),clips=len(v))
            comparisons[f"{method}_vs_{base}"]=delta
    return dict(methods=summary,improvement_differences=comparisons,per_trajectory=per_clip)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("validation","test"),default="validation",nargs="?")
    args=parser.parse_args()
    files=sorted((OUT/args.split).glob("*.json"))
    assert len(files)==10
    rows={p.stem:json.loads(p.read_text()) for p in files}
    selection=json.loads((OUT/"selection.json").read_text())
    result={"positive_is_better":"EPE = comparator minus method; all other metrics = method minus comparator. Sharp PSNR is capped at 120 dB for zero quantized MSE.","unit":"trajectory",
            "training_selection":selection,"all_windows":block(rows,[0,1,2],selection),"maneuver_window":block(rows,[1],selection)}
    (OUT/f"{args.split}-summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["all_windows"]["methods"],indent=2))
