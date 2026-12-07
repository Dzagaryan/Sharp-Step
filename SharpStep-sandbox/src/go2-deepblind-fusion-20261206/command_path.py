"""Refit the whole direct-input finalist with command-conditioned trajectories available in training."""
from study_data import HERE, FLAGS, predictor, motion_maps, Inputs, save_json
from screen import configure, SEEDS, archive_state, trial
from extended_data import GeometryInputs

def enable(dataset):
    for i,r in enumerate(dataset.routes):
        pose=predictor("feature",r.fold)(r.s,r.c,r.g,FLAGS["on"])
        dataset.paths[i]=motion_maps(pose,False)
        if hasattr(dataset,"rotation"):
            pose[:,:,:3]=0;dataset.rotation[i]=motion_maps(pose,False)
    return dataset

def fit_command(arches,stage):
    configure()
    loader=Inputs if stage==1 else GeometryInputs
    tr,va=enable(loader("train")),enable(loader("validation"))
    init=archive_state()
    for arch in sorted(set(arches)):
        for seed in SEEDS:
            if stage==1:trial(arch,"full",seed,tr,va,init,HERE/"command-path")
            else:
                from optical_screen import trial2
                trial2(arch,"full",seed,tr,va,init,role="round2/command-path")
