"""Inject exterior radiance only, preserving the trained restoration network and its central output."""
import argparse
from contextlib import contextmanager
import subprocess
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import outer_field
from convergence_validation import compare, load_frames
from development_inputs import DevelopmentInputs
from exterior_camera import ROOT, HEIGHT, WIDTH, MARGIN, exterior_mask
from outer_study import SEED
from screen import configure
from selection import digest
from shutter_visibility import rows, subsets
from study_data import HERE, save_json, write_rows
from data import read

MODES = ("learned", "reflect", "correct", "rotated")
ARMS = ("path_sensors", "full")
CHECKPOINT = HERE/"outer-field/fits"/f"free_edge-full-{SEED}"/"best.pt"
BAND = 12


class RingBank:
    def __init__(self, path):
        self.by_route = {}
        self.index = {}
        self.mask = exterior_mask(MARGIN)
        for dest in path.iterdir():
            if not (dest/"ready.json").is_file():
                continue
            self.by_route[dest.name] = np.load(dest/"ring.npy", mmap_mode="r")
            records=rows(dest/"frames.csv")
            if self.by_route[dest.name].shape != (len(records), self.mask.sum(), 3):
                raise ValueError(dest)
            for record in records:
                self.index[dest.name,int(record["frame"])] = int(record["ordinal"])

    def context(self, frames, device):
        buffers=[]
        for route, j in frames:
            pixels = self.by_route[route][self.index[route,j]]
            wide = np.zeros((*self.mask.shape,3), dtype="u1")
            wide[self.mask] = pixels
            cut=MARGIN-BAND
            buffers.append(wide[cut:-cut,cut:-cut])
        return torch.as_tensor(np.asarray(buffers),device=device).permute(0,3,1,2).float().div_(255)


@contextmanager
def injected(ring):
    original=outer_field.extend
    calls=[]
    def extend(base, margin, mode):
        if mode!="reflect":
            return original(base,margin,mode)
        if margin!=BAND or base.shape[1]!=3 or ring.shape != (*base.shape[:2],base.shape[2]+2*margin,base.shape[3]+2*margin):
            raise ValueError("Unexpected RGB injection boundary")
        calls.append(True)
        # Discard even hypothetical values in the centre of the diagnostic buffer.
        halo=ring.clone()
        halo[...,margin:-margin,margin:-margin]=0
        return F.pad(base,(margin,margin,margin,margin))+halo
    with patch.object(outer_field,"extend",extend):
        yield
    if len(calls)!=1:
        raise ValueError("Expected one exterior-only injection per restoration")


def predict(net,args,mode,halo):
    if mode=="learned":
        return net(*args,mode="free_edge",margin=BAND)
    if mode=="reflect":
        return net(*args,mode="static_reflect",margin=BAND)
    if mode not in ("correct","rotated"):
        raise ValueError(mode)
    exterior=halo if mode=="correct" else halo.flip((-2,-1))
    with injected(exterior):
        return net(*args,mode="static_reflect",margin=BAND)


def clampscore(pred,ref):
    return (pred.clamp(0,1).mul(255).round()-ref.mul(255).round()).square().mean((1,2,3))


def assure_reg():
    files=(HERE/"exterior_restore.py", HERE/"outer_field.py", HERE/"outer_study.py",ROOT/"protocol.txt",ROOT/"registration.json")
    lock=dict(files={str(p.relative_to(HERE)):digest(p) for p in files},checkpoint=str(CHECKPOINT.relative_to(HERE)),
              seed=SEED, arms=list(ARMS), modes=list(MODES), margin=BAND)
    dest=ROOT/"restoration-registration.json"
    if dest.exists() and read(dest)!=lock:
        raise ValueError("Registered restoration diagnostic changed")
    save_json(dest,lock)


@torch.inference_mode()
def smoke():
    configure()
    weights=HERE/"outer-field/fits"/f"fixed_edge-rgb-{SEED}"/"best.pt"
    net=outer_field.OuterField("free_edge").eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    data=DevelopmentInputs("development_validation")
    bank=RingBank(ROOT/"smoke/routes")
    frames=list(bank.index)
    routes={r.r["key"]:i for i,r in enumerate(data.routes)}
    args,ref=data.batch([(routes[k],j,0,0) for k,j in frames],"full",device="cpu")
    halo=bank.context(frames,"cpu")
    correct=predict(net,args,"correct",halo)
    altered=halo.clone();altered[...,BAND:-BAND,BAND:-BAND]=17.
    torch.testing.assert_close(correct,predict(net,args,"correct",altered),rtol=0,atol=0)
    # A band constructed from the same reflection must exactly reproduce the original output.
    base=net.base(args[0]).float()
    reflected=F.pad(base,(BAND,)*4,mode="reflect")
    original=predict(net,args,"reflect",None)
    torch.testing.assert_close(predict(net,args,"correct",reflected),original,rtol=0,atol=0)
    diffs={m:(predict(net,args,m,halo)-correct).abs().amax().item() for m in ("rotated","learned","reflect")}
    if min(diffs.values())<=0 or not torch.all(torch.isfinite(correct)):
        raise ValueError(diffs)
    save_json(ROOT/"restoration-smoke.json",dict(frames=frames,diagnostic_weights=str(weights.relative_to(HERE)),
              reflected_replay_bitwise=True,center_poison_invariant=True,peak_output_change=diffs,output=list(correct.shape)))


@torch.inference_mode()
def evaluate():
    configure()
    assure_reg()
    bank=RingBank(ROOT/"routes")
    data=DevelopmentInputs("development_validation")
    ids={r.r["key"]:i for i,r in enumerate(data.routes)}
    labels=rows(HERE/"shutter-visibility/development_validation-frames.csv")
    if set(bank.index)!={(r["route"],int(r["frame"])) for r in labels}:
        raise ValueError("Incomplete exterior archive")
    lock=dict(checkpoint_sha256=digest(CHECKPOINT), registration=digest(ROOT/"restoration-registration.json"))
    provenance=ROOT/"weights.json"
    if provenance.exists() and read(provenance)!=lock:
        raise ValueError("Trained checkpoint changed")
    save_json(provenance,lock)
    net=outer_field.OuterField("free_edge").cuda().eval()
    net.load_state_dict(torch.load(CHECKPOINT,map_location="cpu",weights_only=True))
    output=[]
    for route in sorted(bank.by_route):
        path=ROOT/"restored"/(route+".csv")
        if not path.exists():
            records=sorted([r for r in labels if r["route"]==route], key=lambda r:int(r["frame"]))
            ready=[]
            for off in range(0,len(records),2):
                part=records[off:off+2]
                keys=[(route,int(r["frame"])) for r in part]
                halo=bank.context(keys,"cuda")
                batch=[(ids[k],j,0,0) for k,j in keys]
                keep=[{k:r[k] for k in ("family","route","frame")} for r in part]
                with_commands,ref=data.batch(batch,"full")
                without_commands,ref2=data.batch(batch,"path_sensors")
                for i in range(4):
                    torch.testing.assert_close(with_commands[i],without_commands[i],rtol=0,atol=0)
                torch.testing.assert_close(ref2,ref,rtol=0,atol=0)
                if without_commands[4].count_nonzero():
                    raise ValueError("Command-off still contains command values")
                for arm,args in (("path_sensors",without_commands),("full",with_commands)):
                    for mode in MODES:
                        values=clampscore(predict(net,args,mode,halo),ref).tolist()
                        for row,v in zip(keep,values,strict=True):
                            row[mode+"_"+arm]=v
                ready.extend(keep)
            write_rows(path,ready)
            print(route,len(ready),flush=True)
        output.extend(rows(path))
    write_rows(ROOT/"restored-frames.csv",output)
    key=lambda r:(r["family"],r["route"],r["frame"])
    by={key(r):r for r in output}
    if set(by)!={key(r) for r in labels} or len(by)!=len(labels):
        raise ValueError("Incomplete restored frames")
    results=[]; interactions=[]
    for group,part in subsets(labels).items():
        kk=[key(r) for r in part]
        scores={(m,a):{k:float(by[k][m+"_"+a]) for k in kk} for a in ARMS for m in MODES}
        def add(m0,a0,m1,a1):
            results.append(dict(group=group,old=m0,base=a0,new=m1,arm=a1,**compare(scores[m0,a0],scores[m1,a1])))
        for a in ARMS:
            for m in ("learned","reflect","rotated"):
                add(m,a,"correct",a)
        for m in MODES:
            add(m,"path_sensors",m,"full")
        families=sorted({k[0] for k in kk})
        draws=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
        estimates=[]
        for m in ("reflect","correct"):
            fam=np.array([[np.mean([v for k,v in scores[m,a].items() if k[0]==f]) for a in ARMS] for f in families])
            dist=fam[draws].mean(1)
            estimates.append((100*(1-fam[:,1].mean()/fam[:,0].mean()),100*(1-dist[:,1]/dist[:,0])))
        diff=estimates[1][1]-estimates[0][1]
        lo,hi=np.quantile(diff,[.025,.975])
        interactions.append(dict(group=group,frames=len(kk),families=len(families),reflect_command_gain=estimates[0][0],
                                 correct_command_gain=estimates[1][0],change_pp=estimates[1][0]-estimates[0][0],low=lo,high=hi))
    write_rows(ROOT/"restoration-gains.csv",results)
    write_rows(ROOT/"command-interaction.csv",interactions)
    from followup_jobs import publish
    publish()


def queue():
    from followup_jobs import wait_for
    import sys,time
    def available():
        free=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
        return int(free.splitlines()[0])>=5800
    wait_for(lambda:(CHECKPOINT.parent/"done.json").is_file() and (ROOT/"optical-gains.csv").is_file())
    while True:
        wait_for(available)
        with (ROOT/"restore.log").open("a+") as out:
            pos=out.tell()
            result=subprocess.run([sys.executable,"-Bu",__file__,"evaluate"],stdout=out,stderr=subprocess.STDOUT)
            out.seek(pos);log=out.read()
        if result.returncode==0:
            return
        if "torch.OutOfMemoryError" not in log:
            raise RuntimeError("Exterior restoration failed; see restore.log")
        time.sleep(45)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("register","smoke","evaluate","queue"))
    {"register":assure_reg,"smoke":smoke,"evaluate":evaluate,"queue":queue}[p.parse_args().phase]()
