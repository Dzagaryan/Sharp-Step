"""Independent audit of published rows, paired ratios, source checkpoints and actual example."""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import mean
import subprocess
import numpy as np
from PIL import Image
from data import HERE,RUNS,read,dump
from make_report import EXPORT
from clearance import pixels

def records(name):
    with (HERE/"results"/name).open() as f:return list(csv.DictReader(f))

def verify():
    selection=read(HERE/"selection.json");raw=records("frames.csv")
    grouped=defaultdict(list)
    for x in raw:grouped[x["method"]].append(x)
    assert len(selection["main"])==14 and len(raw)==23616 and len(grouped)==41
    routes=[r for r in read(HERE/"routes.json") if r["split"]=="test"]
    index={(r["key"],str(i)) for r in routes for i in r["ids"]}
    assert len(index)==576 and len({r["family"] for r in routes})==12
    summary={(x["section"],x["method"]):x for x in records("scores.csv")}
    route_mean={}
    for name,rows in grouped.items():
        assert {(r["key"],r["frame"]) for r in rows}==index and len(rows)==len(index)
        order=sorted({r["family"] for r in rows})
        for condition in ("all","ordinary","turn"):
            subset=[r for r in rows if condition=="all" or r["kind"]==condition]
            for metric in ("mse","psnr","ssim"):
                values=np.array([mean(float(r[metric]) for r in subset if r["family"]==f) for f in order])
                got=float(summary[condition,name][metric])
                assert abs(float(values.mean())-got)<2e-10
                route_mean[condition,name,metric]=values
        for r in rows:
            assert abs(float(r["psnr"])-10*np.log10(255**2/float(r["mse"])))<1e-10
    rng=np.random.default_rng(641206);sample=rng.integers(12,size=(20000,12))
    for row in records("contrasts.csv"):
        cond=row["section"];a=row["model"];b=row["reference"]
        for metric in ("mse","ssim","psnr"):
            values=route_mean[cond,a,metric]-route_mean[cond,b,metric]
            ci=np.percentile(np.mean(values[sample],axis=1),[2.5,97.5])
            np.testing.assert_allclose([values.mean(),*ci],[float(row[metric+k]) for k in ("_delta","_lo","_hi")],rtol=0,atol=2e-10)
        x=route_mean[cond,a,"mse"];y=route_mean[cond,b,"mse"]
        gain=(1-x[sample].mean(1)/y[sample].mean(1))*100
        np.testing.assert_allclose([100*(1-x.mean()/y.mean()),*np.percentile(gain,[2.5,97.5])],
                                   [float(row[k]) for k in ("mse_gain_pct","gain_lo","gain_hi")],atol=2e-10)
    fixed=records("fixed-weights-frames.csv")
    assert len(fixed)==9216
    look=defaultdict(dict)
    for x in fixed:look[x["method"],int(x["P"]),int(x["D"])][x["key"],x["frame"]]=x
    for rows in look.values():assert set(rows)==index
    modes={"P|D0":((1,0),(0,0)),"P|D1":((1,1),(0,1)),"D|P0":((0,1),(0,0)),"D|P1":((1,1),(1,0)),"PD":((1,1),(0,0))}
    for v in records("fixed-weights-commands.csv"):
        a,b=modes[v["comparison"]]
        def family_values(which):
            rows=list(look[v["method"],*which].values());rows=[r for r in rows if v["section"]=="all" or r["kind"]==v["section"]]
            return np.array([mean(float(r["mse"]) for r in rows if r["family"]==f) for f in sorted({r["family"] for r in rows})])
        x=family_values(a);y=family_values(b);ci=np.percentile(100*(1-x[sample].mean(1)/y[sample].mean(1)),[2.5,97.5])
        np.testing.assert_allclose([100*(1-x.mean()/y.mean()),*ci],[float(v[k]) for k in ("mse_gain_pct","gain_lo","gain_hi")],atol=2e-10)
    manifest=read(HERE/"results/manifest.json")
    for path,expected in manifest.items():
        with (RUNS/path).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==expected,path
    d=next(r for r in routes if r["key"]=="new-07-turn");j=d["ids"].index(52)
    y=np.load(pixels(d)/"sharp.npy",mmap_mode="r")[j]
    out=np.asarray(Image.open(HERE/"examples/best-frame52.png"))
    mse=((out.astype("f8")-y)**2).mean()
    target=next(float(r["mse"]) for r in grouped[selection["best"]] if r["key"]==d["key"] and r["frame"]=="52")
    assert abs(mse-target)<1e-10
    legacy=read(HERE/"legacy-recheck/result.json")
    assert abs(legacy["mean_full_psnr_db"]["DeepBlind"]-28.36438282131327)<1e-8
    main=records("main.csv")
    assert len(main)==14 and {r["model"] for r in main}==set(selection["main"])
    for row in main:
        for metric in ("mse","ssim","psnr"):
            assert abs(float(row[metric])-float(summary["all",row["model"]][metric]))<1e-10
        assert (HERE/row["weights"]).is_file()
    for row in records("models.csv"):
        assert int(row["train_frames"])<=int(row["available_train_frames"])
    text=subprocess.check_output(["pdftotext","-layout",str(EXPORT),"-"]).decode()
    pages=[page for page in text.split("\f") if page.strip()]
    assert len(pages)==9
    for expected in ("65,01","13,72","31,07","576","SharpStep"):
        assert expected in pages[0],expected
    assert "Полный пайплайн" in pages[1] and "участки" in pages[6]
    checks=dict(primary_rows=14,test_frames=576,families=12,per_frame_rows=len(raw),factorial_rows=len(fixed),paired_comparisons=165,
                verified_files=len(manifest),verified_pdf_pages=len(pages),demo_mse=float(mse),
                max_forecast_replay_difference=max(e["max_saved_delta"] for e in read(HERE/"replay-test.json")))
    dump(HERE/"results/verification.json",checks);print(checks)
if __name__=="__main__":verify()
