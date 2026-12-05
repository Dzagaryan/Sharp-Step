"""Compare the first affected control input with independent full simulator interventions."""
import csv
import json
import sys
from pathlib import Path
import struct

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"north-star-frame-deadline-dev-v1"
GAP=ROOT.parent/"north-star-vision-gap-dev-v1"
read=lambda p:json.loads(p.read_text())
rows={(r["route"],r["first_frame"],r["removed_frames"]):r for r in csv.DictReader((ROOT/"windows.csv").open()) if r["source"]=="motion_s-photon_s"}
checks=[]
def check(route,p,g,base,changed,field,group):
    def fingerprint(v):
        return struct.pack("<f",v)
    origin=read(base/"branch.json")["applied"]
    gap=read(changed/"branch.json")["applied"]
    tick=next((x["tick"] for x,y in zip(origin,gap) if fingerprint(x[field])!=fingerprint(y[field])),None)
    value=rows[route,str(p),str(g)]["first_changed_motor_tick"]
    assert tick==(int(value) if value else None),(route,p,g,tick,value)
    checks.append(dict(study=group,route=route,first=p,removed=g,first_changed_motor_tick=tick))
for p in [119,305,337,365]:
    check("collider-02",p,1,OLD/"cases"/f"{p}-base",OLD/"cases"/f"{p}-omit","actual_yaw","single")
for p_s,route in read(GAP/"design.json")["probes"].items():
    for g in [1,2,4,8]:
        check(route,int(p_s),g,GAP/"cases"/f"{p_s}-gap0",GAP/"cases"/f"{p_s}-gap{g}","applied_yaw","burst")
(ROOT/"physical-checks.json").write_text(json.dumps(checks,indent=2)+"\n")
print(f"{len(checks)} independent interventions agree.")
