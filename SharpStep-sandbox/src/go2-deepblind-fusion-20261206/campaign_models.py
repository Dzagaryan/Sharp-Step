"""Model and data recipes for an across-campaign comparison on shared validation images."""
from functools import lru_cache
import fcntl
import json
from pathlib import Path
import numpy as np
import torch
from study_data import HERE, PREVIOUS, ARMS, Inputs
from screen import SEEDS, NAMES, archive_state, trial
from optical_fusion import NAMES2, OpticalFusion
from fusion import Fusion
from extended_data import GeometryInputs
from development_inputs import DevelopmentInputs
from inverse_screen import NAMES3, make_model, FamilyPairs, fit
from phase_fusion import PhaseFusion
from command_path import enable
from selection import digest
from confirm import forward as previous_forward, load_net
from tile_probe import tiled

ROOT=HERE/"round3"
DIRECTORIES={"one":HERE,"two":HERE/"round2","three":ROOT,"cal":HERE/"calibration","long":HERE/"long-budget","phase":HERE/"subpixel-fits","material":HERE/"appearance","crossed":HERE/"crossed-exposures","matched":HERE/"matched-exposures","consistent":HERE/"consistent-exposures","selfshutter":HERE/"self-shutter","crossshutter":HERE/"cross-shutter","patch":HERE/"internal-patches","ambiguity":HERE/"ambiguous-exposures"}
CATALOG={"one":NAMES,"two":NAMES2,"three":NAMES3,"cal":("usr","innovation"),"long":("usr",),"phase":("phase",),"material":("usr",),"crossed":("usr",),"matched":("usr",),"consistent":("usr",),"selfshutter":("usr",),"crossshutter":("usr",),"patch":("recurrence",),"ambiguity":("usr",)}
def enumerate_recipes():
    return [regime+"__"+arch for regime,arches in CATALOG.items() for arch in arches]

def decode(name):
    fields=name.removeprefix("tile__").split("__")
    if len(fields)!=2:raise ValueError(name)
    return fields[0],fields[1]

def folder(name,arm,seed):
    recipe,arch=decode(name)
    if recipe=="archive":
        return PREVIOUS/"fits"/f"{arch}-A-{642501+SEEDS.index(seed)}"
    command=arm=="full_command_path"
    role=ROOT/"command-path"/name.removeprefix("tile__") if command else DIRECTORIES[recipe]
    if command:arm="full"
    if recipe=="phase":return role/f"{arm}-{seed}"
    return role/"fits"/f"{arch}-{arm}-{seed}"

def source(name):
    return decode(name)[0] not in ("one","archive")

def network(name,arm,seed):
    recipe,arch=decode(name)
    if recipe=="archive":
        return load_net("archived-"+arch,arm,seed,json.loads((HERE/"freeze.json").read_text()))
    if recipe=="patch":
        from internal_patch_model import InternalPatchFusion
        net=InternalPatchFusion(arch)
    elif recipe=="three":net=make_model(arch)
    elif recipe=="phase":net=PhaseFusion()
    elif recipe=="one":net=Fusion(arch)
    else:net=OpticalFusion(arch)
    net.load_state_dict(torch.load(folder(name,arm,seed)/"best.pt",weights_only=True,map_location="cpu"))
    return net.cuda().eval()

def predict(name,net,args):
    recipe,arch=decode(name)
    def model(*values):
        return previous_forward("archived-"+arch,net,values) if recipe=="archive" else net(*values)
    return tiled(model,args) if name.startswith("tile__") else model(*args)

@lru_cache(maxsize=3)
def dataset(recipe,split,command,seed=None):
    if recipe=="ambiguity" and split=="train":
        from ambiguity_training import AmbiguousInputs
        data=AmbiguousInputs(split)
        return enable(data) if command else data
    if recipe in ("selfshutter","crossshutter") and split=="train":
        from shutter_supervision import ShutterInputs
        data=ShutterInputs(split)
        return enable(data) if command else data
    if recipe in ("matched","consistent") and split=="train":
        from paired_exposure_training import PairedInputs
        data=PairedInputs(split)
        return enable(data) if command else data
    if recipe=="crossed" and split=="train":
        from crossed_exposures import CrossedInputs
        data=CrossedInputs(split,seed)
        return enable(data) if command else data
    if recipe=="material" and split=="train":
        from appearance_data import AppearanceInputs
        data=AppearanceInputs(split,seed)
        return enable(data) if command else data
    if split=="train" and recipe in ("cal","long","three","patch"):loader=DevelopmentInputs
    elif recipe in ("archive","one"):loader=Inputs
    else:loader=GeometryInputs
    data=loader(split)
    return enable(data) if command else data

@lru_cache(maxsize=1)
def initial():
    return archive_state()

def train_if_missing(name,arm,seed):
    recipe,arch=decode(name)
    dest=folder(name,arm,seed)
    if (dest/"done.json").is_file() or recipe=="archive":return
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/".training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (dest/"done.json").is_file():_fit(name,arm,seed,recipe,arch,dest)

def _fit(name,arm,seed,recipe,arch,dest):
    command=arm=="full_command_path"
    role=ROOT/"command-path"/name.removeprefix("tile__") if command else DIRECTORIES[recipe]
    arm="full" if command else arm
    tr=dataset(recipe,"train",command,seed if recipe in ("material","crossed") else None);va=dataset(recipe,"validation",command)
    if recipe=="one":trial(arch,arm,seed,tr,va,initial(),role)
    elif recipe in ("matched","consistent","selfshutter","crossshutter"):
        from paired_exposure_training import fit as paired_fit
        paired_fit(recipe,arm,seed,tr,va,initial(),role)
    elif recipe=="patch":
        from internal_patch_model import InternalPatchFusion
        from optical_screen import trial2
        trial2(arch,arm,seed,tr,va,initial(),role=role,model_factory=InternalPatchFusion)
    elif recipe=="three":fit(arch,arm,seed,tr,va,FamilyPairs(tr),initial(),role)
    elif recipe=="phase":
        from phase_screen import trial as phase_trial
        phase_trial(arm,tr,va,initial(),seed,role)
    else:
        import optical_screen
        steps,checks=optical_screen.STEPS,optical_screen.CHECKS
        try:
            if recipe=="long":optical_screen.STEPS,optical_screen.CHECKS=4800,(600,1200,2400,3600,4800)
            optical_screen.trial2(arch,arm,seed,tr,va,initial(),role=role)
        finally:optical_screen.STEPS,optical_screen.CHECKS=steps,checks
    if not (dest/"done.json").is_file():raise RuntimeError(dest)
