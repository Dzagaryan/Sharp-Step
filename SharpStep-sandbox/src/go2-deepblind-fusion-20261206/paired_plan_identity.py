"""Audit whether the counterfactual before execution equals the natural sibling inputs."""
import argparse
from collections import defaultdict
import numpy as np
from paired_plans import ROOT, inputs
from screen import configure
from study_data import HERE, save_json, write_rows

def audit(cohort):
    if cohort=="prospective-2" and not (HERE/"round2/freeze.json").is_file():
        raise RuntimeError("Wait for second-series decisions")
    stream,altered,meta,pairs=inputs(cohort)
    groups=defaultdict(list)
    for i,route in enumerate(stream.routes):
        groups[route.r["family"]].append(i)
    rows=[]
    for r in pairs:
        if r["window"]!="before" or not r["identical_inputs_and_target"]:
            continue
        i,j=groups[r["family"]];k=r["frame"]
        for a,b in ((i,j),(j,i)):
            arrays=dict(rgb=(stream.routes[a].x[k],stream.routes[b].x[k]),
                       sharp=(stream.routes[a].y[k],stream.routes[b].y[k]),
                       sensors=(stream.sensors[a][k],stream.sensors[b][k]),
                       commands=(altered[a][0][k],stream.commands[b][k]),
                       trajectory=(altered[a][1][k],stream.command_paths[b][k]))
            record=dict(family=r["family"],frame=k,from_route=stream.routes[a].r["key"],to_route=stream.routes[b].r["key"])
            for name,(u,v) in arrays.items():
                record[name+"_equal"]=int(np.array_equal(u,v))
                record[name+"_max_delta"]=float(np.abs(u.astype("f8")-v.astype("f8")).max())
            rows.append(record)
    dest=ROOT/cohort
    if rows:write_rows(dest/"identity-checks.csv",rows)
    summary=dict(checked_directions=len(rows),pairs=len(rows)//2,families=len({r["family"] for r in rows}),
                 equal={n:sum(r[n+"_equal"] for r in rows) for n in ("rgb","sharp","sensors","commands","trajectory")},
                 unequal_trajectory_max=max((r["trajectory_max_delta"] for r in rows),default=0))
    save_json(dest/"identity-check.json",summary)
    print(summary,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cohort",choices=("prospective-1","prospective-2"))
    args=p.parse_args();configure();audit(args.cohort)
