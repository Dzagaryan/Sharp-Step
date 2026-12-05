"""Report paired stereo match counts on all preassigned time blocks."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ARMS = ("unprocessed","photon","first_blind")
PAIRS = (("first_blind","unprocessed"),("photon","unprocessed"),("first_blind","photon"))


def percent(delta, reference):
    return float(100*delta/reference) if reference else None


def raw_summary(rows):
    scores={arm:np.array([int(r[arm]) for r in rows]) for arm in ARMS}
    summaries={arm:dict(mean=float(vals.mean()), p10=float(np.percentile(vals,10)), median=float(np.median(vals)))
               for arm,vals in scores.items()}
    paired={}
    for a,b in PAIRS:
        x,y=scores[a],scores[b]
        delta=x-y
        mean_diff=float(delta.mean())
        p10_diff=summaries[a]["p10"]-summaries[b]["p10"]
        paired[a+"-"+b]=dict(delta_mean=mean_diff, mean_relative_pct=percent(mean_diff,y.mean()),
                             delta_p10=p10_diff, p10_relative_pct=percent(p10_diff,summaries[b]["p10"]),
                             wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()))
    return dict(n=len(rows),methods=summaries,paired=paired)


def interval(values):
    half=float(t.ppf(.975,5)*np.std(values,ddof=1)/np.sqrt(6))
    mean=float(np.mean(values))
    return [mean-half,mean+half]


def main():
    report={}
    all_slots=[]
    for ride in ("calibration","holdout"):
        rows=[]
        parts=[]
        for b in range(6):
            with (HERE/"scores"/f"{ride}-{b}.csv").open(newline="") as f:
                group=list(csv.DictReader(f))
            assert [int(r["slot"]) for r in group]==list(range(0,480,10))
            assert all(r["ride"]==ride and int(r["block"])==b and int(r["candidate"])==1 and
                       r["unprocessed"]==r["archive"] for r in group)
            assert len(set(r["left_id"] for r in group))==len(group)
            assert len(set(r["right_id"] for r in group))==len(group)
            parts.append(dict(block=b,start_s=float(group[0]["block_s"]),**raw_summary(group)))
            rows+=group
        result=raw_summary(rows)
        for key in result["paired"]:
            ds=[part["paired"][key]["delta_mean"] for part in parts]
            result["paired"][key].update(block_mean_ci95=interval(ds),blocks_positive=sum(d>0 for d in ds))
        report[ride]=dict(**result,blocks=parts)
        all_slots+=rows
    assert len(all_slots)==576
    output=dict(archive_agreements=576,rides=report)
    (HERE/"results.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
