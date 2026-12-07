"""Choose RGB and fully conditioned finalists globally using the same validation families."""
import argparse
import csv
import json
import numpy as np
import torch
from study_data import HERE, ARMS, save_json, write_rows
from screen import configure, SEEDS, mean_mse
from campaign_models import (ROOT,CATALOG,decode,dataset,enumerate_recipes,folder,network,predict,
                             train_if_missing)
from selection import candidates,digest

def read(path):
    return json.loads(path.read_text())

def archived():
    lock=read(HERE/"freeze.json")
    return "archive__"+lock["archived_rgb"]

@torch.inference_mode()
def measure(name,arm,seed):
    recipe,arch=decode(name)
    dest=ROOT/"validation"/f"{name}-{arm}-{seed}.csv"
    if dest.exists():
        with dest.open() as f:return mean_mse([dict(x,mse=float(x["mse"])) for x in csv.DictReader(f)])
    if not name.startswith("tile__"):
        if recipe=="archive":
            document=read(HERE/"diagnostics/rgb-candidates.json")
            return document["by_seed"]["archived-"+arch][str(642501+SEEDS.index(seed))]
        return read(folder(name,arm,seed)/"done.json")["best"]
    net=network(name,arm,seed);va=dataset(recipe,"validation",False)
    rows=[]
    for i,j in va.hard:
        args,ref=va.batch([(i,j,0,0)],arm)
        out=predict(name,net,args)
        mse=(out.clamp(0,1).mul(255).round()-ref.mul(255).round()).square().mean().item()
        r=va.routes[i].r
        rows.append(dict(family=r["family"],route=r["key"],frame=r["ids"][j],mse=mse))
    write_rows(dest,rows)
    return mean_mse(rows)

def mat(names,seeds):
    return {name:{arm:float(np.mean([measure(name,arm,s) for s in seeds])) for arm in ARMS} for name in sorted(names)}

def scan(available=False):
    first=SEEDS[0];complete=[]
    for name in enumerate_recipes():
        if all((folder(name,arm,first)/"done.json").is_file() for arm in ARMS):
            complete.append(name)
        elif not available:raise RuntimeError(f"Incomplete first-seed recipe {name}")
    # Identical native and tiled recipes share weights and are compared on the same images.
    for name in [archived(),*complete]:
        for arm in (("rgb",) if name==archived() else ARMS):
            measure("tile__"+name,arm,first)
    if available:return
    names=complete+["tile__"+n for n in complete]
    m=mat(names,[first]);by_regime={}
    for regime in CATALOG:
        subset={n:v for n,v in m.items() if decode(n)[0]==regime}
        by_regime[regime]=candidates(subset)
    choices=candidates(m)
    family_choices=read(ROOT/"family-nominees.json")["extra"]
    to_replicate=sorted({n for d in [choices,*by_regime.values()] for n in d.values()}|set(family_choices))
    save_json(ROOT/"first-selection.json",dict(choices=choices,choices_by_regime=by_regime,replicate=to_replicate,family_nominations=family_choices,validation_mse=m))
    return to_replicate

def replicate():
    names=scan()
    for seed in SEEDS[1:]:
        for n in names:
            for arm in ARMS:train_if_missing(n,arm,seed)
    for n in [archived(),"tile__"+archived()]:
        for s in SEEDS:measure(n,"rgb",s)
    mat(names,SEEDS)

def freeze():
    names=read(ROOT/"first-selection.json")["replicate"];m=mat(names,SEEDS)
    selected=candidates(m)
    previous=read(HERE/"round2/freeze.json");carry="two__"+previous["selected"]["full"]
    rgb={n:v["rgb"] for n,v in m.items()}
    for n in [archived(),"tile__"+archived(),previous["rgb_baseline_recipe"]]:
        rgb[n]=float(np.mean([measure(n,"rgb",s) for s in SEEDS]))
    base=min(rgb,key=rgb.get)
    budget=read(HERE/"matched-budgets/validation-choice.json")
    for f,h in budget["files"].items():
        if digest(HERE/f)!=h:raise RuntimeError(f)
    extra_arms={budget["short"],budget["long"]}
    if decode(base)[0]!="archive":extra_arms.add(base)
    for n in sorted(extra_arms):
        for arm in ARMS:
            for seed in SEEDS:train_if_missing(n,arm,seed)
    elected=sorted({selected["full"],selected["balanced"]})
    combinations={(n,arm) for n in elected for arm in ARMS}|{(base,"rgb"),(carry,"full")}
    combinations.update((n,arm) for n in extra_arms for arm in ARMS)
    for n in elected:
        for seed in SEEDS:train_if_missing(n,"full_command_path",seed)
        combinations.add((n,"full_command_path"))
    files={}
    for n,t in combinations:
        for s in SEEDS:
            p=folder(n,t,s)/"best.pt";files[str(p)]=digest(p)
    sources=("additional_signal_effects.py","ambiguous_exposures.py","ambiguity_training.py","ambiguous-exposures/protocol.txt","ambiguous-exposures/train/complete.json","ambiguous-exposures/development_validation/complete.json","internal_patch_model.py","internal_patch_study.py","internal-patches/protocol.txt","internal-patches/smoke.json","matched_budgets.py","matched-budgets/protocol.txt","matched-budgets/validation-choice.json","campaign_models.py","round3_select.py","round3_confirm.py","round3/protocol.txt","round3/literature.tsv",
             "inverse_screen.py","inverse_fusion.py","physical_hypotheses.py","exposure_operator.py","phase_fusion.py","phase_screen.py",
             "optical_screen.py","optical_fusion.py","optical_stream.py","development_inputs.py","extended_data.py","tile_probe.py",
             "confirm_stats.py","round3/smoke.json","round3/training-path-residuals.npy","groups/thresholds.json","round2/freeze.json",
             "prospective-3/design.json","prospective-3/routes.json","round3/first-selection.json","round3/family-nominees.json","family_nominees.py","selection_stability.py","study_data.py","prospective.py",
             "screen.py","fusion.py","confirm.py","selection.py","command_path.py","optical_groups.py","optical-groups/protocol.txt",
             "optical-groups/thresholds.json","command_innovation.py","command-innovation/definition.json","command-innovation/protocol.txt","restore.py","appearance_data.py","appearance/protocol.txt","crossed_exposures.py","crossed-exposures/protocol.txt","crossed-exposures/design.json","crossed-exposures/population.json","paired_exposure_training.py","shutter_supervision.py","shutter-supervision/protocol.txt","shutter-supervision/smoke.json","matched-exposures/protocol.txt","matched-exposures/coverage.json","switch_test.py","final_switches.py")
    lock=dict(arches=names,mean_validation=m,selected=selected,baseline_rgb=base,previous_winner=carry,seeds=SEEDS,files=files,
              rgb_selection=rgb,additional_all_arms=sorted(extra_arms),matched_budgets={k:budget[k] for k in ("short","long")},sources={s:digest(HERE/s) for s in sources})
    dest=ROOT/"freeze.json"
    if dest.exists() and read(dest)!=lock:raise RuntimeError("Frozen weights or decisions changed")
    save_json(dest,lock)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("available","replicate","freeze"));mode=p.parse_args().mode
    configure()
    if mode=="available":scan(True)
    elif mode=="replicate":replicate()
    else:freeze()
