"""Compact count of every checked state; exact mode requires equality of all recorded fields."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from data import routes


def summarize(folder):
    reports={r:json.loads((folder/(r+".json")).read_text()) for _,r in routes()}
    assert len(reports)==18 and all([w["first"] for w in row]==[0,12,24,36,48] for row in reports.values())
    output={}
    for mode in ("single","dense"):
        cells=[row[mode] for routes_ in reports.values() for row in routes_]
        fields={}
        for cell in cells:
            for field,v in cell["fields"].items():
                group=fields.setdefault(field,dict(checked=0,different=0,max_abs=0.))
                group["checked"]+=v["checked"];group["different"]+=v["different"]
                group["max_abs"]=max(group["max_abs"],v["max_abs"])
        def describe(k):
            values=[c[k] for c in cells]
            return dict(min=min(values),max=max(values),mean=sum(values)/len(values),sum=sum(values))
        output[mode]=dict(windows=len(cells),updates=sum(c["updates"] for c in cells),
                          named_query_updates=sum(c["query"]*c["updates"] for c in cells),
                          query_count=describe("query"),detected=describe("detected"),kept=describe("kept"),
                          equal_before_fusion_lk=sum(c["forward_backward_shareable"] for c in cells),
                          fields=fields,all_exact=not any(v["different"] for v in fields.values()))
    extras=json.loads((folder/"synthetic.json").read_text())
    output["synthetic"]={k:dict(query=v["query"],detected=v["detected"],kept=v["kept"],
                           all_exact=not any(z["different"] for z in v["fields"].values()))
                         for k,v in extras.items()}
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(summarize(a.directory),sort_keys=True,indent=1)+"\n")

