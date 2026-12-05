"""Summarize each independent family before computing comparisons and uncertainty."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"north-star-ready-point-near-optics-v1"))
import summarize as base


ARM={
    "native_lk":("ready-lk","post","lk"),
    "native_affine":("ready-affine","post","affine"),
    "native_fusion":("ready-fusion","post","fusion"),
    "lk_path_affine":("ready-lk","post","affine"),
    "lk_path_fusion":("ready-lk","post","fusion"),
    "raw_lk":("ready-lk","raw","lk"),
    "raw_affine":("ready-affine","raw","affine"),
    "raw_fusion":("ready-fusion","raw","fusion"),
}
COMPARISONS=(("native_lk","native_fusion"),("native_affine","native_fusion"),
             ("native_lk","lk_path_fusion"),("lk_path_affine","lk_path_fusion"),
             ("raw_lk","native_fusion"),("raw_affine","native_fusion"),
             ("raw_fusion","native_fusion"),("native_lk","native_affine"))


def summarize(folder):
    cases={f.stem:json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))}
    design=json.loads((HERE.parent/"north-star-fusion-native-confirm-v1/design.json").read_text())
    assert {c["clip_id"] for c in design["clips"]}==set(cases)
    cohorts={"first60":(False,False),"tail12":(False,True),"technical_first60":(True,False)}
    output={"received":{r:{a:len(ids) for a,ids in v["receipts"].items()} for r,v in cases.items()}}
    with patch.object(base,"SOURCES",ARM),patch.object(base,"PAIRS",COMPARISONS):
        for phase,(repeated,tail) in cohorts.items():
            data={k:v for k,v in cases.items() if ("repeat" in k)==repeated}
            output[phase]={}
            for scale in ("width192","calibrated"):
                output[phase][scale]={}
                for scope in ("common","all_assigned"):
                    grouped={k:base.route_summary(v,scale,scope,tail) for k,v in data.items()}
                    output[phase][scale][scope]=base.across(grouped)
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("scores",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.scores),sort_keys=True,indent=1,allow_nan=False)+"\n")
