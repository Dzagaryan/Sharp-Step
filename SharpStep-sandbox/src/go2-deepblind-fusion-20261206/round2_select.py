"""Validate all 20 new hypotheses, replicate elected mechanisms and lock the next cohort."""
import collections
import json
import numpy as np
from screen import configure,SEEDS,archive_state
from study_data import HERE,ARMS,save_json
from selection import candidates,digest
from optical_fusion import NAMES2
from optical_screen import trial2
from extended_data import GeometryInputs

ROOT=HERE/"round2"
def matrix(arches,seeds):
    return {a:{t:float(np.mean([json.loads((ROOT/"fits"/f"{a}-{t}-{s}"/"done.json").read_text())["best"] for s in seeds])) for t in ARMS} for a in arches}
def first():
    m=matrix(NAMES2,SEEDS[:1]);chosen=candidates(m)
    save_json(ROOT/"first-selection.json",dict(choices=chosen,validation_mse=m))
    return sorted(set(chosen.values()))
def replicate():
    arches=first()
    configure();tr=GeometryInputs("train");va=GeometryInputs("validation");init=archive_state()
    for seed in SEEDS[1:]:
        for a in arches:
            for t in ARMS:trial2(a,t,seed,tr,va,init)
def freeze():
    arches=first();m=matrix(arches,SEEDS);chosen=candidates(m)
    previous=json.loads((HERE/"freeze.json").read_text())
    base=previous["baseline_rgb"]
    m1=previous["mean_validation"]
    if base.startswith("archived-"):br=previous["archive_mean_validation"][base.removeprefix("archived-")]
    else:br=m1[base]["rgb"]
    if m[chosen["rgb"]]["rgb"]<br:base=chosen["rgb"]
    within=base
    from round2_rgb import choose
    rgb_decision=choose(within)
    from rgb_validation_audit import run as audit_rgb
    audit_rgb()
    base=rgb_decision["winner"]
    # Include the previous best full for a direct, paired architecture comparison on the same fresh cameras.
    carry=previous["selected"]["full"]
    from command_path import fit_command
    elected=set([chosen["full"],chosen["balanced"]])
    fit_command(elected,2)
    files={}
    for a in elected:
        for seed in SEEDS:
            p=ROOT/"command-path"/"fits"/f"{a}-full-{seed}"/"best.pt"
            files[str(p.relative_to(HERE))]=digest(p)
    for a in set(chosen.values())|{base,within,carry}:
        for t in ARMS:
            if a not in arches and t!="rgb" and a!=carry:continue
            for seed in SEEDS:
                if "__" in a:
                    from campaign_models import folder
                    p=folder(a,t,seed)/"best.pt"
                elif a in NAMES2:
                    p=ROOT/"fits"/f"{a}-{t}-{seed}"/"best.pt"
                elif a.startswith("archived-"):continue
                else:
                    p=HERE/"fits"/f"{a}-{t}-{seed}"/"best.pt"
                files[str(p.relative_to(HERE)) if p.is_relative_to(HERE) else str(p)]=digest(p)
    lock=dict(arches=arches,mean_validation=m,selected=chosen,baseline_rgb=base,within_budget_rgb=within,rgb_baseline_recipe=rgb_decision["recipe"],previous_winner=carry,seeds=SEEDS,files=files,
        sources={s:digest(HERE/s) for s in ("optical_fusion.py","extended_data.py","optical_screen.py","round2_select.py","optical_stream.py",
                "round2_confirm.py","confirm_stats.py","round2/protocol.txt","round2/literature.tsv","prospective-2/design.json",
                "innovation_maneuvers.py","innovation-maneuvers/protocol.txt","innovation-maneuvers/design.json","innovation-maneuvers/routes.json","innovation-maneuvers/selector-audit.json","command_innovation.py","command-innovation/protocol.txt","command-innovation/definition.json","round2_rgb.py","rgb_validation_audit.py","round2/rgb-selection/frame-audit.json","campaign_models.py","tile_probe.py","phase_fusion.py","phase_screen.py","inverse_screen.py","development_inputs.py",
                "appearance_data.py","crossed_exposures.py","paired_exposure_training.py","round2/rgb-selection/first-selection.json",
                "round2/rgb-selection/selection.json","round2/rgb-selection/protocol.txt","round2/first-selection.json",
                "prospective-2/routes.json","maneuvers/routes.json","groups/thresholds.json","freeze.json")})
    p=ROOT/"freeze.json"
    if p.exists() and json.loads(p.read_text())!=lock:raise ValueError("Frozen weights or source changed")
    save_json(p,lock)
if __name__=="__main__":
    import sys
    {"replicate":replicate,"freeze":freeze}[sys.argv[1]]()
