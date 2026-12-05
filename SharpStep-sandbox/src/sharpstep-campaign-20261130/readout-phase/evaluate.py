from pathlib import Path
import json
import time
import numpy as np
HERE=Path(__file__).resolve().parent
COLUMNS=["requested_fresh_pct","own_fresh_pct","available_rgb_full_db","available_rgb_crop8_db","own_available_full_db",
    "emitted_rgb_at_requested_db","emitted_rgb_at_capture_db","common_track_epe_px192","common_coverage_pct","valid_lk_pct","nonempty_pct"]
def summarize(records):
    all_routes=[];request=[];own=[];released=[];margins=[]
    for key in sorted({z["job"][0] for z in records}):
        rows=[];assert sum(z["job"][0]==key for z in records)==2
        for z in records:
            if key!=z["job"][0]:
                continue
            assert len(z["rows"])==12
            for r,op in zip(z["rows"],z["vision"]):
                first=r["first"];req=(first-r["request"])*1e-6 if first is not None else np.inf
                act=(first-r["actual"])*1e-6 if first is not None else np.inf
                a=r["buf_actual"];b=r["buf_request"]
                rows.append([100.*(req<=1000/30),100.*(act<=1000/30),*b["db"],a["db"][0],
                    r["sharp_request"][0],r["sharp_actual"][0],np.nan if b["epe"] is None else b["epe"],
                    100.*(b["epe"] is not None),100.*r["track_valid"],100.*(b["frame"]>=0)])
                own.append(act);request.append(req);released.append((op["done"]-r["actual"])*1e-6);margins.append(r["latch_margin_ms"])
        a=np.array(rows)
        all_routes.append(np.nansum(a,axis=0)/np.isfinite(a).sum(0).clip(1))
    v=np.stack(all_routes)
    def p95(a):
        u=np.quantile(a,.95,method="inverted_cdf");return float(u) if np.isfinite(u) else None
    return v,dict(means=v.mean(0).tolist(),request_p95_ms=p95(request),capture_p95_ms=p95(own),never_read=int(np.isinf(request).sum()),
        rgb_ready_p95_ms=p95(released),min_latch_margin_ms=min(margins))
def report():
    while len(list((HERE/"test").glob("*/*.json")))<384:
        time.sleep(2)
    items=[json.loads(p.read_text()) for p in (HERE/"test").glob("*/*.json")];result={}
    idx=np.random.default_rng(864214).integers(12,size=(16000,12))
    for l in (50,200):
        section={};bank={}
        for ms in (4,8):
            for m in ("photon","video"):
                for shift in (0,-3):
                    a=[r for r in items if r["job"][2:]==[l,ms,m,shift]];assert len(a)==24
                    arr,stats=summarize(a);name=f"{ms}-{m}-{shift}";section[name]=stats;bank[name]=arr
                d=bank[f"{ms}-{m}--3"]-bank[f"{ms}-{m}-0"];d[:,7]*=-1
                section[f"{ms}-{m}-earlier_gain"]=dict(mean=d.mean(0).tolist(),ci=np.quantile(d[idx].mean(1),[.025,.975],axis=0).T.tolist())
        result[l]=section
    (HERE/"results.json").write_text(json.dumps(dict(columns=COLUMNS,by_light=result,jobs=len(items),
        native_families=12,receiver_packets=sum(len(r["motor"]) for r in items)),indent=1,allow_nan=False)+"\n")
if __name__=="__main__":
    report()
