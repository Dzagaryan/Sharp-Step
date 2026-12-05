"""Describe interactions after unblinding. Keep every registered route and window."""
import json
from pathlib import Path

import numpy as np
from aggregate import base


HERE=Path(__file__).resolve().parent


def calculate():
    arm={"lk":"ready-lk","affine":"ready-affine","fusion":"ready-fusion"}
    routes={}
    for file in sorted((HERE/"scores").glob("*.json")):
        if "repeat" in file.stem:
            continue
        case=json.loads(file.read_text())
        support=[]
        grid={key:[] for key in arm}
        for win in case["windows"][:5]:
            mask=np.array(win["common"],dtype=bool)
            count=int(mask.sum())
            support.append(count)
            if count==0:
                continue
            for path,source in arm.items():
                rec=win["paths"][source]
                assert rec["all_receipts"]
                single={}
                for tr,data in rec["streams"]["post"].items():
                    r=data["scales"]["width192"]
                    epe=float(np.mean(np.array(r["endpoint"])[mask]))
                    keep=float(np.mean(np.array(r["kept"])[mask]))
                    single[tr]={"epe":epe,"retention":keep}
                grid[path].append(single)
        route={"points_per_window":support,"grid":grid,"reductions":{}}
        for mode in ("registered","point_weighted_sensitivity"):
            npos=[k for k in support if k]
            weights=None if mode=="registered" else npos
            means={p:{tr:float(np.average([w[tr]["epe"] for w in ws],weights=weights)) for tr in arm} for p,ws in grid.items()}
            contrasts={}
            for b in ("lk","affine"):
                own=means[b][b]-means["fusion"]["fusion"]
                algorithm=.5*((means[b][b]-means[b]["fusion"])+(means["fusion"][b]-means["fusion"]["fusion"]))
                path=.5*((means[b][b]-means["fusion"][b])+(means[b]["fusion"]-means["fusion"]["fusion"]))
                assert abs(algorithm+path-own)<1e-12
                contrasts[b]={"native":own,"algorithm":algorithm,"path":path}
            route["reductions"][mode]=contrasts
        routes[file.stem]=route
    summary={}
    for mode in ("registered","point_weighted_sensitivity"):
        summary[mode]={b:{k:base.stats([r["reductions"][mode][b][k] for r in routes.values()])
                          for k in ("native","algorithm","path")} for b in ("lk","affine")}
    return {"routes":routes,"effects":summary}


if __name__=="__main__":
    (HERE/"path-effects.json").write_text(json.dumps(calculate(),sort_keys=True,indent=1,allow_nan=False)+"\n")
