"""Small independent acceptance reader. Exit 2 with --require-primary if a scientific gate fails."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent

def read(name):
    return json.loads((ROOT/name).read_text())

def verify_file(path, expected):
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=expected:raise ValueError(f"Hash mismatch for {path}")

def manifest(name):
    for line in (ROOT/name).read_text().splitlines():
        digest,path=line.split("  ",1)
        verify_file(ROOT/path,digest)

def verify():
    for key in ("completed.sha256","registration.sha256","scoring.sha256","scores.sha256","repeated-result.sha256"):
        manifest(key)
    design=read("design.json");r=read("results.json");c=r["counts"]
    assert len(design["assignments"])==c["routes"]==12
    assert len(design["order"])==c["streams"]==72 and len(design["calibration"])==c["calibrations"]==144
    assert len(r["routes"])==72 and c["frames"]==7344 and c["subsamples"]==c["frames"]*24 and c["actors"]==72*174
    assert r["primary_bound_quantile"]==.05/12
    checks={}
    for kind in ("stop","go"):
        p=r["contrasts"][kind+"/R8/F8"];m=p["metrics"]
        gates={k:m[k]["lower"] is not None and m[k]["lower"]>0 for k in ("full","crop")}
        for key,limit in (("epe",.020),("retention",.03),("age_loss",1.),("absolute_age",1000/30)):
            gates[key]=m[key]["upper"] is not None and m[key]["upper"]<=limit and m[key].get("supported_starts",12)==12
        assert gates==p["primary_gates"] and r["primary_pass"][kind+"/R8/F8"]==all(gates.values())
        checks[kind]=gates
    technical=c["pace"]==72
    assert technical==r["technical_pass"]
    return dict(checks=checks,technical=technical,primary=technical and all(all(x.values()) for x in checks.values()))

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--require-primary",action="store_true");args=parser.parse_args()
    result=verify();print(json.dumps(result,indent=2))
    if args.require_primary and not result["primary"]:sys.exit(2)
