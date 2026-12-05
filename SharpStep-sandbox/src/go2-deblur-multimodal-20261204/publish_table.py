"""One row per selected deployment pipeline, with quality, paired effects, data and cost."""
import csv
from collections import defaultdict
from analyze import write
from data import HERE,read

def dataset(filename):
    with (HERE/"results"/filename).open() as f:return list(csv.DictReader(f))

def build():
    sel=read(HERE/"selection.json")
    scores={(r["method"],r["section"]):r for r in dataset("scores.csv")}
    diff={r["comparison"]:r for r in dataset("contrasts.csv") if r["section"]=="all"}
    models={r["method"]:r for r in dataset("models.csv")}
    timing={r["method"]:r for r in dataset("profile.csv")}
    results=[]
    for label,key in sel["main"].items():
        model=models[label];profile=timing[label];a=scores[label,"all"]
        kind,arm,width=sel["candidates"][key]["config"]
        inp={1:"RGB",2:"RGB + S path",3:"RGB + S path + sensors",4:"RGB + C path + sensors + commands"}[arm]
        if kind.startswith("end"):inp="RGB + sensors + commands (end to end)"
        row=dict(model=label,checkpoint=key,inputs=inp,frames=576,routes=24,independent_starts=12)
        for k in ("mse","psnr","ssim"):
            for suffix in ("","_lo","_hi"):row[k+suffix]=a[k+suffix]
            for suffix in ("_delta","_lo","_hi"):row[k+"_vs_best_rgb"+suffix]=diff[label+"-vs-bestRGB"][k+suffix]
            for sec in ("ordinary","turn"):row[k+"_"+sec]=scores[label,sec][k]
        for k in ("params","trainable","steps","train_routes","train_frames","available_train_routes","available_train_frames","step_ms","train_vram_mib"):
            row[k]=model[k]
        row.update(predictor_params=profile["predictor_params"],pipeline_params=profile["pipeline_params"],
                   ms_p50=profile["p50_ms"],ms_p95=profile["p95_ms"],gpu_mib=profile["max_mib"],
                   fit_phase=model["phase"],author_train_images={"gyro":"14600","naf":"2103","blind":"unknown"}.get(kind,"0"),
                   author_train_routes="unknown" if kind in ("gyro","naf","blind") else "0",
                   validation_mse=model["validation_mse"],weights="weights/"+key+"/"+sel["candidates"][key]["phase"]+".pt")
        results.append(row)
    write("main.csv",results)
if __name__=="__main__":build()
