"""Descriptive within-start contrasts and complete on-policy transition metrics."""
import argparse,importlib.util,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/"north-star-observed-light-live-dev-v1"
sp=importlib.util.spec_from_file_location("frozen_aggregation",PREV/"summarize.py")
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
def read(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,indent=1,allow_nan=False)+"\n")
def agg(xs):
    v=old.groups(xs)
    switches=[x["switch"] for x in xs]
    for k in ("pre_wrong","post_wrong","before_samples","after_samples"):
        v[k]=sum(x[k] for x in switches)
    v["transition_reflectance_mix"]=len(switches)
    v["multiple_packet_polls"]=sum(x["pace"]["multipacket_polls"] for x in xs)
    v["extra_same_slot"]=sum(x["pace"]["extra_packets_in_shared_slot"] for x in xs)
    v["missing_ids"]=sum(len(x["pace"]["unconsumed_ids"]) for x in xs)
    v["geometry_valid"]=sum(x["geometry"]["valid"] for x in xs)
    v["drops_by_limit"]={k:sum(not v["pace"]["checks"][k] for v in xs) for k in xs[0]["pace"]["checks"]}
    per={}
    for phase in ("pre","transition","settle","steady"):
        z={"full_db":[],"crop_db":[]}
        for x in xs:
            sw=x["switch"]["frame"];n=len(x["programmed_ms"])
            subset={"pre":range(sw),"transition":[sw],"settle":range(sw+1,min(sw+3,n)),"steady":range(sw+3,n)}[phase]
            for k in z:z[k].extend(x["video"]["quality_by_frame"]["available"][k][i] for i in subset)
        per[phase]=dict(frames=len(z["full_db"]),**{k:float(np.mean(ys)) for k,ys in z.items()})
    v["temporal_psnr"]=per
    return v
def main(base,scores,out):
    d=read(base/"design.json");rows=[read(scores/("-".join(row)+".json")) for row in d["order"]]
    by={(x["route"],x["arm"],x["kind"]):x for x in rows}
    groups={};pairs={};detail={}
    for scope,parity in (("all",None),("dark-to-bright",50),("bright-to-dark",5000)):
        candidates=[r for r,b in d["assignments"] if parity is None or by[r,"L","go"]["switch"]["before"]==parity]
        for kind in ("stop","go"):
            for arm in d["arms"]:
                xs=[by[n,arm,kind] for n in candidates]
                groups["/".join((scope,kind,arm))]=agg(xs)
            for arm in ("F8","F20"):
                base_arms=[by[n,arm,kind] for n in candidates];new_arms=[by[n,"L",kind] for n in candidates]
                ref=agg(base_arms);new=agg(new_arms)
                rr={n:old.pair(by[n,arm,kind],by[n,"L",kind]) for n in candidates}
                den=sum(v["endpoints"] for v in rr.values())
                p={field:new["quality"][field]-ref["quality"][field] for field in ("full_db","crop_db","epe","retention") if all(k["quality"][field] is not None for k in (ref,new))}
                p.update(common_center_gain=ref["common_p95"]-new["common_p95"],own_center_gain=ref["own_ack_p95"]-new["own_ack_p95"],
                        endpoints=den,matched_epe_gain=sum(w["endpoints"]*w["common_epe_gain"] for w in rr.values() if w["endpoints"])/den if den else None,
                        mean_state_common_psnr_gain={k:float(np.mean([v["common_psnr_gain_db"][k] for v in rr.values()])) for k in ("full_db","crop_db")},
                        earlier=sum(v["earlier"] for v in rr.values()),same=sum(v["same"] for v in rr.values()),later=sum(v["later"] for v in rr.values()),
                        unpaired=sum(v["unpaired"] for v in rr.values()),states=rr)
                pairs["/".join((scope,kind,arm,"L"))]=p
    for x in rows:
        key="/".join((x["route"],x["kind"],x["arm"]))
        detail[key]={k:x[k] for k in ("switch","programmed_ms","observer_ms","lead_ms","lead_scheduled_ms","source_ids","source_misses","program_fallback","decision_labels","first_red","last_safe","stop","timely","extra_cm","omit_extra_cm","pace","exact_twin","geometry","false_frames")}
    counts=dict(streams=len(rows),steady_eligible=sum(x["pace"]["eligible"] for x in rows),epochs=len(d["assignments"]),doses=len(d["calibration"]),
        optical=sum(x["subsamples"] for x in rows),raw=sum(x["replayed_raw"] for x in rows),mixed=len(rows),
        actual_acks=sum(sum(v is not None for v in x["common_age_ms"]) for x in rows),actors=sum(x["actor_count"] for x in rows),
        timely_stops=sum(x["timely"] for x in rows),go_false=sum(bool(x["false_frames"]) for x in rows if x["kind"]=="go"),
        twins=sum(x["exact_twin"] for x in rows),missing=sum(len(x["pace"]["unconsumed_ids"]) for x in rows),
        pre_open=sum(sum(m>=0 for m in x["pre_margin_ms"]) for x in rows),timing_fallback=sum(len(x["program_fallback"]) for x in rows))
    save(out/"results.json",dict(counts=counts,groups=groups,contrasts=pairs,routes=detail))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--scores",type=Path,default=HERE/"scores");ap.add_argument("--out",type=Path,default=HERE);a=ap.parse_args();main(HERE,a.scores,a.out)
