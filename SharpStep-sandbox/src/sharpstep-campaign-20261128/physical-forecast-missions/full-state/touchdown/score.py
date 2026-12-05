"""Check entire physical foot-state archives and score all identifiable conditional groups."""
import json,sys,tarfile
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/"audit-clock"))
from audit import ROOT,FEET,zarr_array


def main():
    frozen=json.loads((H.parent/"frozen.json").read_text())
    matched=json.loads((H.parent/"audit-clock/audit.json").read_text())["missions"]
    labels={};cohorts={k:[] for k in ("no_rise_no_update","no_rise_update","rise_no_update","rise_update")}
    for tag in frozen["holdout"]:
        with tarfile.open(ROOT/tag/"anymal_state_state_estimator.tar") as arc:
            base="anymal_state_state_estimator/";t=zarr_array(arc,base+"timestamp");feet={}
            for name in FEET:
                a=zarr_array(arc,base+name+"_contact")
                assert len(a)==len(t)
                val,count=np.unique(a,return_counts=True)
                rise=np.flatnonzero((a[:-1]==0)&(a[1:]==1))+1
                feet[name]=dict(counts={str(int(x)):int(n) for x,n in zip(val,count)},transitions=int(sum(np.diff(a)!=0)),
                                rises=len(rise),rises_with_valid_step=int(sum((t[rise]-t[rise-1])<=.020)))
            labels[tag]=dict(n=len(t),duration_s=float(t[-1]-t[0]),feet=feet)
        # An all-one source stream makes the 40 ms rising-edge mask identically false,
        # independently of image timestamps. Do not silently apply this shortcut to variable labels.
        assert all(v["counts"]=={"1":len(t)} and v["rises"]==0 for v in feet.values())
        a,b=matched[tag]["all"],matched[tag]["updates"]
        n=a["n"]-b["n"]
        cohorts["no_rise_update"].append(dict(tag=tag,**b))
        cohorts["no_rise_no_update"].append(dict(tag=tag,n=n,**{
            key:(a[key]*a["n"]-b[key]*b["n"])/n for key in ("body","current")}))
    summary={}
    for label,rows in cohorts.items():
        if not rows:
            summary[label]=dict(missions=0,frames=0,body=None,current=None,percent=None,ci95=None);continue
        b=np.array([r["body"] for r in rows]);p=np.array([r["current"] for r in rows])
        draw=np.random.default_rng(391172).integers(len(rows),size=(20000,len(rows)))
        lo,hi=np.quantile(100*(1-p[draw].mean(1)/b[draw].mean(1)),[.025,.975])
        summary[label]=dict(missions=len(rows),frames=sum(r["n"] for r in rows),body=float(b.mean()),
                            current=float(p.mean()),difference_mrad=float((b-p).mean()),
                            percent=float(100*(1-p.mean()/b.mean())),ci95=[lo,hi])
    samples=sum(v["n"] for v in labels.values())
    out=dict(missions=len(labels),state_timestamps=samples,individual_foot_labels=4*samples,all_labels_equal_one=True,
             label_audit=labels,eligible=summary,contact_modifier_ci=None,interaction_ci=None,
             reason="No rising edges on any foot in any mission; no common missions available for contact contrast.",
             population="Four binary fields are the state estimator outputs recorded by the source, not physical force plates.")
    (H/"results.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
