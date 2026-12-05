from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_text())
seeds = read(HERE/"design.json")["clips"]
records = [read(HERE/"scores"/(s["clip_id"]+".json")) for s in seeds]
assert len(records)==45
out = dict(assigned=len(records), windows=sum(len(r["windows"]) for r in records),
           receipts={s["clip_id"]:read(HERE/"outcomes"/(s["clip_id"]+".json"))["status"] for s in seeds},
           n_routes_with_windows=sum(bool(r["windows"]) for r in records), lights={})
competitors = [f"fixed{ms}{extra}" for ms in (4,8,12,20) for extra in ("","_color")]
for light in (50,200,1000):
    vals = []
    traces = []
    anchors = []
    for route in records:
        rows = [r for r in route["outcomes"] if r["light"]==light]
        if not rows:
            continue
        vals.append({})
        tracks = {}
        for m in rows[0]["methods"]:
            d = np.mean([r["methods"][m]["db"] for r in rows],axis=0)
            mse = np.mean([r["methods"][m]["mse"] for r in rows],axis=0)
            vals[-1][m] = np.r_[d,10*np.log10(255**2/mse)]
            for tracker in ("standard","gaussian"):
                for scope in ("all","near"):
                    tr = [r["methods"][m]["tracks"][tracker][scope] for r in rows if scope in r["methods"][m]["tracks"][tracker]]
                    if tr:
                        tracks[m,tracker,scope] = np.mean([[a["epe"],a["ret"]] for a in tr],axis=0)
        traces.append(tracks)
        anchors.append(sum(r["methods"]["fixed8"]["tracks"]["standard"]["all"]["n"] for r in rows))
    matrices = {m:np.array([v[m] for v in vals]) for m in vals[0]}
    n = len(vals)
    draw = np.random.default_rng(6209428).integers(n,size=(20000,n))
    def describe(x):
        return dict(gain=x.mean(0).tolist(), ci=np.quantile(x[draw].mean(1),[.025,.975],axis=0).T.tolist())
    rgb = {}
    for a in ("dense","gyro_dense","gyro","dense_color"):
        pairs = {b:describe(matrices[a]-matrices[b]) for b in competitors}
        mins = np.stack([matrices[a]-matrices[b] for b in competitors],axis=1)
        bs = mins[draw].mean(1).min(1)
        rgb[a] = dict(pairs=pairs, mean_worst=mins.mean(0).min(0).tolist(),
                      worst_ci=np.quantile(bs,[.025,.975],axis=0).T.tolist())
    dif = {a+"-"+b:describe(matrices[a]-matrices[b]) for a,b in (("gyro_dense","dense"),("dense_color","dense"),("gyro","dense"))}
    track_report = {}
    for scope in ("all","near"):
        des = [r for r in traces if ("fixed8","standard",scope) in r]
        if not des:
            continue
        vec = {(m,t):np.array([r[m,t,scope] for r in des]) for m in matrices for t in ("standard","gaussian")}
        d = np.random.default_rng(6209428).integers(len(des),size=(20000,len(des)))
        pairs = {}
        for current in ("dense","gyro_dense","gyro"):
            for tracker in ("standard","gaussian"):
                ref = vec[current,tracker]
                x = np.stack([(ref-vec[m,t])*[-1,1] for m in competitors for t in ("standard","gaussian")],axis=1)
                bs = x[d].mean(1).min(1)
                match = (ref-vec["fixed8",tracker])*[-1,1]
                pairs[current+"-"+tracker] = dict(worst=x.mean(0).min(0).tolist(),
                   ci=np.quantile(bs,[.025,.975],axis=0).T.tolist(), matched=match.mean(0).tolist(),
                   matched_ci=np.quantile(match[d].mean(1),[.025,.975],axis=0).T.tolist())
        track_report[scope] = dict(routes=len(des), means={m+"-"+t:v.mean(0).tolist() for (m,t),v in vec.items()},pairs=pairs)
    out["lights"][light] = dict(rgb=rgb, deltas=dif, means={m:v.mean(0).tolist() for m,v in matrices.items()},
                                tracks=track_report,anchors=sum(anchors))
    print(light,"RGB dense",rgb["dense"]["mean_worst"][:2],rgb["dense"]["worst_ci"][:2],
          "color",rgb["dense_color"]["mean_worst"][:2],"LK dense",track_report["all"]["pairs"]["dense-standard"])
(HERE/"results.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
