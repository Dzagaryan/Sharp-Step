"""Exact rational lower floor for unchanged exposure lengths on altered camera phases."""
from collections import Counter
from pathlib import Path
import json
import math

here=Path(__file__).resolve().parent
# A unit of one twelfth of a millisecond represents 30/50/200 Hz, 2/8 ms
# exposures, and all chosen quarter-millisecond offsets with integers.
def ceil_multiple(t,step):
    return ((t+step-1)//step)*step
def quantile(values):
    h=Counter(values)
    rank=math.ceil(.95*sum(h.values()))
    cumulative=0
    for slot,num in sorted(h.items()):
        cumulative+=num
        if cumulative>=rank:return slot/12
def evaluate(seq,offset):
    ages=[]
    for i,ms in seq:
        c=200+400*i+offset
        finish=ceil_multiple(c+6*ms,60)
        ages.append(ceil_multiple(finish,240)-c)
    return quantile(ages)
def read(p):
    return json.loads(p.read_text())
values={}
for family in ("north-star-window-live-v1","north-star-window-command-live-v1"):
    path=here.parent/family
    d=read(path/"design.json")
    by={a:[] for a in d["arms"]}
    for row in d["order"]:
        camera=read(path/"cases"/"-".join(row)/"vision/camera.json")["frames"]
        for f in camera:
            i=f["frame_id"];ms=f["exposure_ms"]
            finish=ceil_multiple(200+400*i+6*ms,60)
            assert abs(finish/12000-f["complete_native_s"])<1.e-8
            if row[-1]=="stop":by[row[2]].append((i,ms))
    for tag,seq in by.items():
        assert len(seq)==918
        result=[evaluate(seq,off) for off in range(0,240,3)]
        values[family+"/"+tag]=dict(floor_ms=result,zero_phase=result[0],best_floor=min(result),
            offsets_for_best_ms=[i/4 for i,v in enumerate(result) if v==min(result)])
output=dict(offsets_ms=[i/4 for i in range(80)],arms=values)
(here/"results.json").write_text(json.dumps(output,indent=2)+"\n")
for key,r in values.items():print(key,round(r["zero_phase"],3),round(r["best_floor"],3),r["offsets_for_best_ms"])
