"""One comparison table with the selected four arms, model size, timing and paired gains."""
import csv
from envrun import ROOT,OLD
from data import read
from summary_stats import save_rows

def read_rows(split,name):
    with (ROOT/"results"/split/(name+".csv")).open() as f:return list(csv.DictReader(f))

def build():
    lock=read(ROOT/"freeze.json");profile=read(ROOT/"profile.json")
    out=[]
    for split in lock["cohorts"]:
        groups={r["group"]:r for r in read_rows(split,"full-stream-groups")}
        effects={(r["group"],r["comparison"]):r for r in read_rows(split,"full-stream-gains")}
        matched={(r["group"],r["comparison"]):r for r in read_rows(split,"gains")}
        for r in read_rows(split,"full-stream-main"):
            a=r["arm"];g=r["group"];n=groups[g]
            ref={"A":"A","B":"A","C":"A","D":"C"}[a]
            pair=a+"_vs_"+ref
            zero={"gain":0.,"low":0.,"high":0.}
            gain=zero if a=="A" else effects[g,pair]
            same=(zero if a=="A" else matched[g,"matched_"+pair]) if g=="strong" else {}
            pr=profile[a]
            out.append(dict(cohort=split,group=g,input=a,model=r["model"],frames=n["frames"],routes=n["routes"],families=n["families"],
                mse=r["mse"],psnr_db=r["psnr"],ssim=r["ssim"],versus=ref,gain_pct=gain["gain"],ci95_low=gain["low"],ci95_high=gain["high"],
                same_arch_gain_pct=same.get("gain",""),same_arch_ci95_low=same.get("low",""),same_arch_ci95_high=same.get("high",""),
                restoration_parameters=pr["restorer_params"],pose_parameters=pr["predictor_params"],total_parameters=pr["total"],
                median_ms=pr["ms_p50"],p95_ms=pr["ms_p95"]))
    save_rows(ROOT/"results"/"main-table.csv",out)
if __name__=="__main__":build()
