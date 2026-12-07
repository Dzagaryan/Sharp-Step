"""One comparison table with the selected four arms, model size, timing and paired gains."""
import csv
from envrun import ROOT,OLD
from data import read
from summary_stats import save_rows

INPUTS = {
    "A": "Картинка",
    "B": "Картинка + траектория камеры",
    "C": "Картинка + датчики + траектория камеры",
    "D": "Картинка + датчики + команды + траектория камеры",
}
POSE_SOURCE = {"A": "—", "B": "По датчикам", "C": "По датчикам", "D": "По датчикам и командам"}
ARCH = {
    "spatial": "Пространственная карта", "temporal": "Временные энкодеры",
    "trust": "Адаптивное доверие", "nominal": "Номинальное движение",
    "inverse": "Фильтрация на трёх глубинах", "consistency": "Повторное размытие",
    "no_delta": "Без разности углов", "oracle": "Временные энкодеры с истинной траекторией",
    "inverse_oracle": "Фильтрация на трёх глубинах с истинной траекторией",
    "consistency_oracle": "Повторное размытие с истинной траекторией",
}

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
                median_ms=pr["ms_p50"],p95_ms=pr["ms_p95"],
                backbone="DeepBlind", model_inputs=INPUTS[a], architecture=ARCH[lock["selected"][a]],
                trajectory_source=POSE_SOURCE[a], reference_model=lock["primary"][ref],
                reference_inputs=INPUTS[ref], reference_architecture=ARCH[lock["selected"][ref]],
                same_arch_reference_model=(lock["selected"][a]+"-"+ref) if same else ""))
    save_rows(ROOT/"results"/"main-table.csv",out)
if __name__=="__main__":build()
