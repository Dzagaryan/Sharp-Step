"""Index all runs, including losing designs and the supplemental RGB control."""
from envrun import ROOT,OLD
from data import read,dump
from fit_study import SEEDS,STEPS
from summary_stats import save_rows

def main():
    rows=[]
    for f in sorted((ROOT/"fits").glob("*/done.json")):
        trial=read(f)
        step=min(trial["history"],key=lambda row:row["val_strong_mse"])["step"]
        rows.append(dict(architecture=trial["arch"],arm=trial["arm"],seed=trial["seed"],parameters=trial["parameters"],
            best_update=step,val_strong_mse=trial["val"],fit_seconds=trial["seconds"],
            weights=str((f.parent/"best.pt").relative_to(ROOT)),history=str((f.parent/"history.json").relative_to(ROOT))))
    (ROOT/"results").mkdir(exist_ok=True)
    save_rows(ROOT/"results"/"trials.csv",rows)
    if (ROOT/"freeze.json").exists():
        lock=read(ROOT/"freeze.json");selected=[]
        for arm,arch in lock["selected"].items():
            for seed in SEEDS:
                name=arch+"-"+arm
                motion="" if arm=="A" else "predictors/"+("nominal" if arch=="nominal" else "feature")+"_-1.pt"
                selected.append(dict(arm=arm,architecture=arch,seed=seed,restorer=f"fits/{name}-{seed}/best.pt",
                            sha256=lock["checkpoint_hashes"][name][str(seed)],pose_predictor=motion,
                            pose_sha256=lock["predictors"][motion.split("/")[-1]] if motion else ""))
        save_rows(ROOT/"results"/"selected-weights.csv",selected)
    dump(ROOT/"training-config.json",dict(train_index=str(OLD/"routes.json"),author=str(ROOT.parent/"go2-published-baselines.uqFOEQkd/DeepBlind.hdf5"),
        selection_index=str(ROOT/"freeze.json"),input_schedule="A,B,C,D",seeds=list(SEEDS),updates=STEPS,freeze_base_for_first=120,
        batch=4,crop_px=[96,96],probability_sample_from_strong=.65,optimizer="AdamW",adapter_lr=.0005,base_lr=.000015,
        weight_decay=.0001,schedule="cosine annealing over all 840 updates",eta_min=1e-6,max_grad_norm=2.,
        validation_steps=[120,420,840],primary_validation="family-balanced RGB8 strong-frame MSE",
        p_withhold_whole_command_path=.2,p_withhold_component_if_path_kept=.12,command_masks_independent_between_paths=True,
        predictor_oof_folds=3,predictor_updates=800,predictor_batch=96,predictor_lr=.0008,
        shutter_ms=20,pose_offsets_ms=[-10,-5,0,5,10],raw_history_lookback_ms=[0,5,10,15,20,30,50,80,120,200],
        primary_strong_threshold_px384=4.37,main_trained_runs=sum(r["architecture"]!="oldrgb" for r in rows),
        extra_matched_archive_runs=sum(r["architecture"]=="oldrgb" for r in rows)))
if __name__=="__main__":main()
