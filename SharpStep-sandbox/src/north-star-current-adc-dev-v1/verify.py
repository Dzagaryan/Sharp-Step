"""The second run must match every scientific value; wall-clock measurements vary."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def check(base, repeat):
    a=read(base);b=read(repeat)
    timings={}
    for rec in (a,b):
        samples=[sum(f[k].pop("total_ms") for k in ("adc8","adc14")) for f in rec["frames"]]
        for f in rec["frames"]:
            for k in ("adc8","adc14"):f[k].pop("tone_ms")
        assert min(samples)>0
    assert a==b
    return len(a["frames"]),len(a["outputs"])


if __name__=="__main__":
    files=sorted((ROOT/"scores").glob("*.json"))
    assert len(files)==8
    counts=[check(p,ROOT/"repeat"/p.name) for p in files]
    total=sum(n*m for n,m in counts)
    print(json.dumps({"paths":len(files),"same_physical_centers":sum(n for n,m in counts),
                      "identical_RGB_outputs_and_detections":total,"identical_GEOMETRY_and_scores":True},indent=2))
