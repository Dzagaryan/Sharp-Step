"""Verify one-to-one pairing and illustrate a matched change of blur with the identical sharp target."""
import csv
import numpy as np
from PIL import Image
from crossed_exposures import ROOT,plan,reference
from study_data import save_json,write_rows

def main():
    pairs,routes=plan();images={k:reference(v) for k,v in routes.items()}
    donors=set();centers=set();summaries=[]
    for p in pairs:
        d=ROOT/"training"/p["motion"]
        alt=np.load(d/"x.npy",mmap_mode="r");ref=np.load(d/"y.npy",mmap_mode="r")
        with (d/"frames.csv").open() as f:rows=list(csv.DictReader(f))
        for row in rows:
            i,j=int(row["motion_frame"]),int(row["center_frame"])
            a,b=(p["motion"],i),(p["scene"],j)
            if a in donors or b in centers or routes[a[0]]["family"]==routes[b[0]]["family"]:raise ValueError((a,b))
            donors.add(a);centers.add(b)
            if int(row["used_native"]):continue
            np.testing.assert_array_equal(ref[i],images[b[0]][1][j])
            actual=images[b[0]][0][j]
            delta=actual.astype("f4")-alt[i]
            summaries.append(dict(motion=a[0],motion_frame=i,center=b[0],center_frame=j,
                                  rms=np.sqrt(np.square(delta).mean()),same_raw=int(np.array_equal(actual,alt[i]))))
    if donors!=centers or len(donors)!=3600:raise ValueError("coverage")
    ordered=sorted(summaries,key=lambda v:(v["rms"],v["motion"],v["motion_frame"]))
    sample=ordered[round(.75*(len(ordered)-1))]
    i,j=sample["motion_frame"],sample["center_frame"]
    d=ROOT/"training"/sample["motion"]
    blur=np.load(d/"x.npy",mmap_mode="r")[i]
    native,sharp=(v[j] for v in images[sample["center"]])
    delta=np.square(native.astype("f4")-blur).mean(2)
    choices=[(float(delta[y:y+96,x:x+128].mean()),x,y) for x in (0,128,256) for y in (0,60,120)]
    val,x,y=max(choices)
    out=ROOT/"example";out.mkdir(exist_ok=True)
    for k,img in (("native",native),("crossed",blur),("sharp",sharp)):
        Image.fromarray(img[y:y+96,x:x+128]).save(out/(k+".png"))
    write_rows(ROOT/"pair-audit.csv",summaries)
    rms=np.array([r["rms"] for r in summaries])
    save_json(ROOT/"audit.json",dict(motions=len(donors),centers=len(centers),verified_sharp=len(summaries),
                  identical_raw=sum(r["same_raw"] for r in summaries),median_rms=float(np.median(rms)),illustration={
                  **{k:(float(v) if k=="rms" else v) for k,v in sample.items()},"x":x,"y":y,"width":128,"height":96,
                  "criterion":"75th percentile of whole-image paired difference, then most changed of nine fixed windows"}))

if __name__=="__main__":main()
