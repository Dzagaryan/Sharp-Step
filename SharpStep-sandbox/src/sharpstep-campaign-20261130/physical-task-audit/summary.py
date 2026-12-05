"""Compute mission-weighted outcomes and prespecified motion strata."""
import json
from collections import Counter

import numpy as np
from scipy.stats import spearmanr

from sensors import HERE, MISSIONS


def summary(rows):
    if not rows:
        return None
    refs=[r["ref"] for r in rows]
    out=dict(n=len(rows),zero_deg=float(np.mean([r["angle_deg"] for r in refs])),
             row_sensitivity_mean=float(np.mean([r["rowtime_max_shift_deg"] for r in refs])),
             row_sensitivity_p95=float(np.quantile([r["rowtime_max_shift_deg"] for r in refs],.95)),
             row_sensitivity_max=max(r["rowtime_max_shift_deg"] for r in refs),
             contact_known=sum(r["contact"] is not None for r in refs), contact_count=sum(bool(r["contact"]) for r in refs),
             angle_median_deg=float(np.median([r["angle_deg"] for r in refs])),
             angle_max_deg=max(r["angle_deg"] for r in refs))
    arms={}
    for arm in ("raw","photon","first_blind"):
        entries=[r["arms"][arm] for r in rows]
        angles=np.array([r["angle_deg"] for r in refs])
        errors=np.array([r["error_deg"] for r in entries])
        inv=np.array([r["error_inverse_deg"] for r in entries])
        valid=np.array([x["pose"] is not None for x in entries])
        # Sign requires a nontrivial true rotation, otherwise a tie is uninformative.
        directed=valid & (angles>=1)
        survival=[x["counts"][-1]/x["counts"][0] if x["counts"][0] else 0 for x in entries]
        arms[arm]=dict(mean_error=float(errors.mean()),median_error=float(np.median(errors)),
                       p90_error=float(np.quantile(errors,.9)),valid=int(valid.sum()),
                       valid_mean_error=float(errors[valid].mean()) if valid.any() else None,
                       positive_direction=int((directed & (errors<inv)).sum()),direction_denom=int(directed.sum()),
                       mean_survival=float(np.mean(survival)),mean_initialized=float(np.mean([x["counts"][0] for x in entries])),
                       models=dict(Counter(r["model"] for r in entries)))
    out["arms"]=arms
    return out


def aggregate(group):
    usable=[r for r in group if r is not None]
    if not usable:
        return None
    listing=[r["arms"] for r in usable]
    arms={}
    for method in ("raw","photon","first_blind"):
        values=[m[method] for m in listing]
        arms[method]=dict(e=float(np.mean([m["mean_error"] for m in values])),valid=sum(m["valid"] for m in values),
                          direction=[sum(m["positive_direction"] for m in values),sum(m["direction_denom"] for m in values)],
                          survival=float(np.mean([m["mean_survival"] for m in values])))
    pair=np.array([m["raw"]["mean_error"]-m["first_blind"]["mean_error"] for m in listing])
    rng=np.random.default_rng(391172)
    draw=rng.integers(len(pair),size=(20000,len(pair)))
    return dict(rows=sum(r["n"] for r in usable),missions=len(usable),arms=arms,
                zero_deg=float(np.mean([r["zero_deg"] for r in usable])),
                raw_minus_blind=float(pair.mean()),positive_missions=int((pair>0).sum()),
                ci=np.quantile(pair[draw].mean(1),[.025,.975]).tolist())


def main():
    result={}
    for tag in MISSIONS:
        allrows=json.loads((HERE/(tag+".json")).read_text())
        rows=[r for r in allrows if r["ref"]["eligible"]]
        def take(f):
            return summary([r for r in rows if f(r["ref"])])
        groups=dict(all=summary(rows),turn_high=take(lambda r:r["angle_deg"]>=5),turn_low=take(lambda r:r["angle_deg"]<5),
                    trace_high=take(lambda r:max(r["trace_px"])>=1),trace_low=take(lambda r:max(r["trace_px"])<1))
        result[tag]=dict(assigned=len(allrows),excluded=dict(Counter(r["ref"].get("reason") for r in allrows if not r["ref"]["eligible"])),
                         groups=groups)
    overall={k:aggregate([m["groups"][k] for m in result.values()]) for k in ("all","turn_high","turn_low","trace_high","trace_low")}
    (HERE/"results.json").write_text(json.dumps(dict(missions=result,summary=overall),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

