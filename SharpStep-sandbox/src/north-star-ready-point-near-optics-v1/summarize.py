"""Keep routes as independent units for confidence intervals. Do not count technical repeats."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
from scipy.stats import binomtest, t


SOURCES = {
    "native_affine": ("ready-affine", "post", "affine"),
    "native_lk": ("ready-lk", "post", "lk"),
    "affine_path_lk": ("ready-affine", "post", "lk"),
    "lk_path_affine": ("ready-lk", "post", "affine"),
    "affine_raw": ("ready-affine", "raw", "affine"),
    "lk_raw": ("ready-lk", "raw", "lk"),
    "affine_sharp": ("ready-affine", "sharp", "affine"),
    "lk_sharp": ("ready-lk", "sharp", "lk"),
}
PAIRS = (
    ("native_lk","native_affine"), ("affine_path_lk","native_affine"),
    ("native_lk","lk_path_affine"), ("lk_raw","native_affine"),
    ("affine_raw","native_affine"), ("lk_raw","native_lk"),
    ("native_affine","affine_sharp"), ("native_lk","lk_sharp"),
)


def stats(values):
    if not values:
        return {"n":0, "mean":None, "ci":None, "sign_p":None}
    data = np.asarray(values)
    mean = float(data.mean())
    half = float(data.std(ddof=1)*t.ppf(.975,len(data)-1)/np.sqrt(len(data))) if len(data)>1 else None
    signed = data[data!=0]
    return {"n":len(data), "mean":mean, "ci":None if half is None else [mean-half,mean+half],
            "positive":int(np.sum(data>0)), "sign_p":float(binomtest(int((signed>0).sum()),len(signed)).pvalue) if len(signed) else None}


def window_mean(row, method, scope, scale):
    arm, stream, tracker = SOURCES[method]
    path = row["paths"][arm]
    measured = path["streams"][stream][tracker]["scales"][scale]
    sharp_ok = np.array(path["eligible"], dtype=bool)
    mask = np.array(row["common"], dtype=bool) if scope=="common" else np.ones(len(sharp_ok), bool)
    if not mask.any():
        return None
    endpoint = np.where(sharp_ok,measured["endpoint"],2.)
    kept = np.asarray(measured["kept"], dtype=bool) & sharp_ok
    if not path["all_receipts"] and stream=="post":
        endpoint[:] = 2
        kept[:] = False
    return float(endpoint[mask].mean()),float(kept[mask].mean())


def route_summary(case, scale, scope, tail=False):
    wins = case["windows"][5:] if tail else case["windows"][:5]
    arms = {}
    for name, (arm, stream, _) in SOURCES.items():
        measured = [x for w in wins if (x:=window_mean(w,name,scope,scale)) is not None]
        row = {"epe":None, "retention":None}
        if measured:
            row["epe"], row["retention"] = [float(v) for v in np.mean(measured,axis=0)]
        if stream in case["photo"][arm]:
            for k, series in case["photo"][arm][stream].items():
                row[k] = statistics.mean(series[60:] if tail else series[:60])
        arms[name] = row
    return {"assigned_windows":len(wins), "initial":sum(len(w["common"]) for w in wins),
            "common_points":sum(sum(w["common"]) for w in wins), "common_windows":sum(any(w["common"]) for w in wins),
            "detected_windows":sum(bool(w["common"]) for w in wins), "methods":arms}


def across(rows):
    methods = {}
    for name in SOURCES:
        to_sum = [r["methods"][name] for r in rows.values()]
        methods[name] = {k:stats([x[k] for x in to_sum if x[k] is not None]) for k in to_sum[0]}
    comparisons = {}
    for base, candidate in PAIRS:
        deltas = {}
        for metric in methods[base].keys() & methods[candidate].keys():
            by_id = {}
            for rid,row in rows.items():
                b,c = row["methods"][base][metric],row["methods"][candidate][metric]
                if b is not None and c is not None:
                    by_id[rid] = b-c if metric=="epe" else c-b
            deltas[metric] = {**stats(list(by_id.values())), "route_deltas":by_id}
        passing = {"epe":.02,"retention":-.03,"full":-.1,"crop8":-.1}
        meets = all(k in deltas and deltas[k]["ci"] is not None and deltas[k]["ci"][0]>=v for k,v in passing.items())
        comparisons[candidate+" vs "+base] = {"gain":deltas,"passes_all_four_lower_bounds":meets}
    counts = {k:sum(x[k] for x in rows.values()) for k in ("assigned_windows","initial","common_points","common_windows","detected_windows")}
    counts["routes_with_common"] = sum(row["common_windows"]>0 for row in rows.values())
    return {"coverage":counts, "methods":methods, "comparisons":comparisons, "routes":rows}


def summarize(directory):
    cases = {f.stem:json.loads(f.read_text()) for f in sorted(directory.glob("*.json"))}
    primary = {k:v for k,v in cases.items() if "repeat" not in k}
    repeats = {k:v for k,v in cases.items() if "repeat" in k}
    assert len(primary)==6 and len(repeats)==1
    result = {"receipts":{k:{arm:len(v) for arm,v in case["receipts"].items()} for k,case in cases.items()}}
    for kind, source, tail in (("first60",primary,False),("tail12",primary,True),("technical_first60",repeats,False)):
        result[kind]={}
        for scale in ("width192","calibrated"):
            result[kind][scale] = {}
            for scope in ("common","all_assigned"):
                result[kind][scale][scope] = across({k:route_summary(v,scale,scope,tail) for k,v in source.items()})
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scores",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(summarize(args.scores),sort_keys=True,allow_nan=False,indent=1)+"\n")
