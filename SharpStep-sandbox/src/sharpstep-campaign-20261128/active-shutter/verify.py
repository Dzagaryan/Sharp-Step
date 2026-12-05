"""Validate the frozen policies and oracle headroom independently on the recorded pair scores."""
import csv
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    records=list(csv.DictReader((HERE/"test.csv").open()))
    threshold=json.loads((HERE/"thresholds.json").read_text())["full"]
    results=json.loads((HERE/"results.json").read_text())["full"]["all"]
    for name in ("sensor","plan","truth","fixed8","fixed20","oracle"):
        choices=[]
        scores=[]
        for r in records:
            if name.startswith("fixed"):
                ms=int(name[5:])
            elif name=="oracle":
                ms=max((8,20), key=lambda x:float(r[f"psnr{x}"]))
            else:
                ms=8 if float(r[name])>threshold[name] else 20
            assert ms==int(r["selected_"+name])
            choices.append(ms)
            scores.append(float(r[f"psnr{ms}"]))
        assert math.isclose(sum(scores)/len(scores),results["policies"][name]["psnr"],abs_tol=1e-12)
        assert choices.count(8)==results["policies"][name]["gs8"]
    assert len({(r["clip"],r["frame"]) for r in records})==54
    assert all(float(r["psnr8"])>float(r["psnr20"]) for r in records)
    print("54/54 matched exposures verified, 324 threshold/fixed/oracle decisions")


if __name__=="__main__":
    main()
