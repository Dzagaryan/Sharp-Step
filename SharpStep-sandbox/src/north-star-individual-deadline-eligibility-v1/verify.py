"""Recalculate eligibility, statuses, phase identities and timing from the persisted rows."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/"north-star-half-individual-clock-dev-v1"
D=json.loads((SRC/"design.json").read_text())
R=json.loads((HERE/"results.json").read_text())


def status(dose, bracket):
    if dose["applied_tick"] is None:
        return "unused"
    if bracket["status"]=="unknown":
        return "used_unidentified"
    if dose["age_ms"] <= bracket["lower_ms"]+1e-7:
        return "timely"
    if dose["age_ms"] >= bracket["upper_ms"]-1e-7:
        return "late"
    return "used_unidentified"


def count():
    totals={name:{k:0 for k in ("assigned","used","unused","timely","late","used_unidentified")} for name in ("clone","1","2","X")}
    horizons={key:0 for key in ("C100","P100","C200","P200","C300","P300")}
    rows=[]
    for rid,record in R["routes"].items():
        key=rid+"-half"
        for group,row in record["probes"].items():
            f=row["frame"]
            for dose,data in row["doses"].items():
                ev=json.loads((SRC/"cases"/(key+"-"+("clone" if dose=="clone" else group[0]+dose))/"events.json").read_text())
                source=D["admission"][key]
                expected={int(k):{i for i in ids if i!=f} for k,ids in source.items()}
                ages=[]
                for a in ev["acts"]:
                    assert ({i for i in a["released"] if i!=f}==expected[a["tick"]])
                    if a["selected"]==f: ages.append(1000*(a["sim"]-(f+.5)/30))
                assert len(ages)==int(data["applied_tick"] is not None)
                if ages: assert abs(ages[0]-data["age_ms"])<1e-6
                for name,grid in (("C",data["centers"]),("P",data["physics"])):
                    for h in (100,200,300):
                        supported=[s for s in grid if s["ms"]<=h+1e-7 and s["excess_px"] is not None]
                        v=data[name+str(h)]
                        assert len(supported)==v["common"]==v["samples"]
                        assert max(s["excess_px"] for s in supported)==v["peak"]
                if dose!="clone":
                    assert data["other_releases"]==71 and data["other_used"]==71
                t=totals[dose];t["assigned"]+=1;t["used"]+=bool(ages)
                t[status(data,row["deadlines"]["C300"])]+=1
            for k,v in row["deadlines"].items():horizons[k]+= v["status"]=="bounded"
            if row["deadlines"]["C300"]["status"]=="bounded":
                applied=row["doses"]["1"]
                rows.append(dict(route=rid,frame=f,baseline_age_ms=row["doses"]["clone"]["age_ms"],
                                 delayed_age_ms=applied["age_ms"],first_visible_on_30hz_ms=applied["C300"]["first_ms"],
                                 first_visible_on_200hz_ms=applied["P300"]["first_ms"],peak_200hz_px=applied["P300"]["peak"],
                                 span_200hz_ms=applied["P300"]["longest_sampled_span_ms"],
                                 physics_grid_points=applied["P300"]["samples"]))
    assert totals["clone"]["timely"]==R["stream"]["timely"]
    return dict(native_shifts_including_withheld=totals,identified_by_horizon=horizons,
                bounded=rows,all_33_33_inside_bracket=all(r["baseline_age_ms"]<1000/30<r["delayed_age_ms"] for r in rows))


if __name__=="__main__":
    import sys
    Path(sys.argv[1]).write_text(json.dumps(count(),indent=1,sort_keys=True,allow_nan=False)+"\n")

