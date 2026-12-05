from pathlib import Path
import json
import time
import numpy as np
HERE=Path(__file__).resolve().parent
COLS=("timely_correct_request_pct","fresh_request_pct","timely_correct_actual_pct","fresh_actual_pct","buffer_request_db","own_capture_full_db",
    "buffer_point_capped_px192","valid_track_pct","common_target_visible_pct","never_used_pct","buffer_nonempty_pct")
def facts(records):
    keys=sorted({v["case"][0] for v in records});assert len(keys)==12 and len(records)==24
    arr=[];ages=[];stage=[]
    for key in keys:
        rows=[]
        for z in records:
            if key!=z["case"][0]:
                continue
            for r,op,pub in zip(z["rows"],z["vision"],z["stamps"]):
                first=r["first"]
                age=lambda clock:(first-r[clock])/1e6 if first is not None else np.inf
                g=age("request")<=1000/30;a=age("actual")<=1000/30;ages.append(age("actual"))
                e=r["observation_error_request"];o=r["observation_error_actual"];buf=r["buf_request"]
                rows.append([100.*(g and e is not None and e<=2),100.*g,100.*(a and o is not None and o<=2),100.*a,
                    buf["db"][0],r["sharp_actual"][0],min(12.,buf["epe"]) if buf["epe"] is not None else 12.,
                    100.*op["valid"],100.*buf["visible"],100.*(first is None),100.*(buf["frame"]>=0)])
                stage.append([(pub["entered"]-pub["ready"])*1e-6,(op["read"]-pub["entered"])*1e-6,
                    (op["done"]-op["read"])*1e-6,(op["feature"]-op["done"])*1e-6])
        arr.append(np.mean(rows,0))
    p95=np.quantile(ages,.95,method="inverted_cdf");arr=np.stack(arr)
    return arr,dict(means=arr.mean(0).tolist(),age_p95=float(p95) if np.isfinite(p95) else None,
        stage_median_p95_ms=np.percentile(stage,[50,95],axis=0).tolist())
def main():
    selection=json.loads((HERE/"selection.json").read_text())
    while len(list((HERE/"test").glob("*/*.json")))<360:
        time.sleep(2)
    records=[json.loads(p.read_text()) for p in (HERE/"test").glob("*/*.json")]
    result={}
    idx=np.random.default_rng(86471).integers(12,size=(16000,12))
    for arm,choice in selection.items():
        l,ms,mode=arm.split("-");v=choice["tracker"];base={}
        for x in records:
            key,start,ll,ss,m,shift,bus,alg=x["case"]
            if int(l)==ll and int(ms)==ss and mode==m:
                base.setdefault(f"{shift}/{bus}/{alg}",[]).append(x)
        arrays={};stats={}
        for k,r in base.items():
            arrays[k],stats[k]=facts(r)
            # Same trajectories and observations across transports must generate exactly the same colors and features.
            if "/pipe/" in k:
                ring={tuple(z["case"][:6]):z for z in base[k.replace("/pipe/","/ring/")]}
                for z in r:
                    other=ring[tuple(z["case"][:6])]
                    assert [(q["rgb_crc"],q["input_sha"],q["valid"],q["xy"]) for q in z["vision"]]==[(q["rgb_crc"],q["input_sha"],q["valid"],q["xy"]) for q in other["vision"]]
        effects={}
        cand=arrays[f"-2/ring/{v}"]
        for name,other in (("vs_original",arrays["-2/pipe/single"]),("bus_at_new_tracker",arrays[f"-2/pipe/{v}"]),
            ("tracker_at_new_bus",arrays["-2/ring/single"]),("phase_at_new_hardware",arrays[f"0/ring/{v}"])):
            d=cand-other;d[:,6]*=-1;d[:,9]*=-1
            effects[name]=dict(mean=d.mean(0).tolist(),ci=np.quantile(d[idx].mean(1),[.025,.975],axis=0).T.tolist())
        result[arm]=dict(groups=stats,gain=effects)
    out=dict(columns=COLS,actuator_messages=sum(len(z["motor"]) for z in records),experiments=len(records),all_raw_color_coordinate_transport_equivalence=True,groups=result)
    (HERE/"results.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
