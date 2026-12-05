"""Paired shutter and restoration effects on the nine registered physical forks."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
FINE=RUNS/"north-star-preview-finetune-v1"
OPT=RUNS/"north-star-preview-optics-v1"
SOURCE=RUNS/"north-star-preview-forks-v1"
CORES={26,27,28,29}
WEIGHT="44b38ee7970cc064d5783cd087fe720bca2e4ecdc16c264ca85b0fcd118f0c7f"
assert os.sched_getaffinity(0)==CORES
# The prior evaluator only used these affinity setters to choose its benchmark cores.
with patch.object(os,"sched_setaffinity",lambda *_:None):
    spec=importlib.util.spec_from_file_location("frozen_finetune",FINE/"evaluate.py")
    frozen=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
import numpy as np
from replay import Optics
from restoration_gs import rgb_history
from scipy.spatial.transform import Rotation
FIDS=range(30,48)
WINDOWS={"primary":range(30,42),"secondary":range(36,48)}
CELLS=("SS","CS","SC","CC","photon_s")
METRICS=("epe_px192","retention","psnr_full_db","psnr_crop8_db")
read=lambda path:json.loads(path.read_text())
sha=frozen.sha_array
def file_sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(path,data): path.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda v:v.item())+"\n")

def score(indices,sharp,depth,position,orient,outputs):
    ids=list(indices);gt=np.stack([sharp[i] for i in ids])
    truth,n,_=frozen.reference_tracks(frozen.grayscale(gt)[0],np.stack([depth[i] for i in ids]),position[ids],orient[ids],max_depth=1.)
    frames={k:np.stack([outputs[k][i] for i in ids]) for k in CELLS}
    gray={"sharp":frozen.grayscale(gt),**{k:frozen.grayscale(arr) for k,arr in frames.items()}}
    alive,eligible,err=frozen.score_track_endpoints(gray,truth,2.,2.)
    support=int(eligible.sum())
    assert support>0
    out={}
    for key,rgb in frames.items():
        diff=rgb.astype("f8")-gt
        def psnr(arr):return float(np.mean(10*np.log10(255**2/np.mean(arr**2,axis=(1,2,3)))))
        retained=int(alive[key][-1,eligible].sum())
        out[key]=dict(epe_px192=float(np.mean(err[key])),retention=retained/support,retained=retained,
                      psnr_full_db=psnr(diff),psnr_crop8_db=psnr(diff[:,8:-8,8:-8]),output_sha256=sha(rgb))
    return dict(eligible=support,visible=int(truth.shape[1]),detected=int(n),methods=out)

def run_case(name,weights,heads,grid,tmp,previous):
    case=SOURCE/"cases"/name;v=case/"vision"
    state=frozen.history.take(case);poses=frozen.history.pred(state,heads)
    shutter=next(e for e in read(case/"preview-events.json")["events"] if e["kind"]=="shutter_choice")
    expected=2 if abs(shutter["observer_packet"]["yaw_rad_s"])>0 else 8
    assert shutter["frame_id"]==36 and shutter["sensor_shadow_ms"]==8 and shutter["chosen_ms"]==expected
    stages=read(v/"photon-stages.json");seed=read(v/"controller.json")["seed"]
    assert stages["restoration"]=="photon_s" and stages["light"]==1000
    live={x["frame_id"]:x for x in stages["frames"]}
    with np.load(v/"photon-rgb.npz") as f: native=f["noisy_rgb"];native_s=f["enhanced_rgb"]
    with np.load(v/"frames.npz") as f:position=f["origin"];orient=f["rotation"]
    view=frozen.Renderer.from_pose(position[0],orient[0],seed,True)
    optic=Optics(view,state["time_s"],state["camera_position_m"],state["camera_orientation_wxyz"],seed)
    old_optics=read(OPT/"evaluated"/(name+".json"))["response"];stacks={k:{} for k in ("S","C")}
    rawproof=[];sharp={};depth={};anchor_live=0
    for i in range(28,48):
        current=live[i];ms=current["exposure_ms"]
        assert ms==(expected if i==36 else 8) and sha(native[i])==current["noisy_rgb_sha256"] and sha(native_s[i])==current["enhanced_rgb_sha256"]
        for m in sorted({8,ms}):
            clean,new_rgb=optic.acquire(i,m);fingerprint=sha(new_rgb)
            actual=ms==m
            if actual:
                assert clean==current["integrated_rgb_sha256"] and fingerprint==current["noisy_rgb_sha256"],(name,i,m,"native")
                assert np.array_equal(new_rgb,native[i])
            prior=None
            if str(i) in old_optics:
                prior=old_optics[str(i)][str(m)]
                assert clean==prior["clean_sha"] and fingerprint==prior["raw_sha"]
            rawproof.append(dict(frame=i,ms=m,clean_sha=clean,raw_sha=fingerprint,native_observed=actual,prior_optics=prior is not None))
            if m==8: stacks["S"][i]=new_rgb
            if m==ms:stacks["C"][i]=new_rgb
        if i in FIDS:
            view.paint(position[i],orient[i]);sharp[i]=frozen.to_uint8(view.linear);depth[i]=view.depth.copy()
    optic.noise.close()
    assert [i for i in range(28,48) if sha(stacks["S"][i])!=sha(stacks["C"][i])]==([36] if expected==2 else [])
    outputs={k:{} for k in CELLS};histories=[];guidance_hash=[];calls=0
    anchor=frozen.PhotonServo(tmp,seed,"sensor",90,capture="fixed8",restoration="photon_s",light=1000)
    for i in FIDS:
        cache={}
        for pre in ("S","C"):
            exposure=8 if pre=="S" else live[i]["exposure_ms"]
            block=np.stack([stacks[pre][j] for j in (i-2,i-1,i)])
            actual_history=rgb_history(block,2)
            assert np.array_equal(actual_history,np.concatenate([stacks[pre][j].transpose(2,0,1) for j in (i,i-1,i-2)]))
            hh=sha(actual_history)
            histories.append(dict(frame=i,pre=pre,current_previous1_previous2=[sha(stacks[pre][j]) for j in (i,i-1,i-2)],history_sha256=hh))
            for post,g in (("S","S"),("C","preview60")):
                pose=frozen.shutter_pose(poses[g][i],exposure)
                ph=sha(pose)
                guidance_hash.append(dict(frame=i,cell=pre+post,ms=exposure,pose_sha256=ph))
                if (hh,ph) not in cache:
                    cache[hh,ph]=frozen.restore_frame(block,2,pose,grid,weights,depth=1.5)
                    calls+=1
                outputs[pre+post][i]=cache[hh,ph]
        anchor.plan[i]={"exposure_ms":8}
        anchor.maps[i]=frozen.make_maps(anchor,poses["S"][i],8)
        out=anchor.restored_image({"index":i,"raw":stacks["S"][i]},None);outputs["photon_s"][i]=out
        if live[i]["exposure_ms"]==8:
            assert sha(out)==live[i]["enhanced_rgb_sha256"] and np.array_equal(out,native_s[i]),(name,i,"anchor")
            anchor_live+=1
    by_frame={i:[r["history_sha256"] for r in histories if r["frame"]==i] for i in FIDS}
    changed=[i for i,pair in by_frame.items() if pair[0]!=pair[1]]
    assert changed==([36,37,38] if expected==2 else [])
    for a,b in (("SS","CS"),("SC","CC")):
        assert all(np.array_equal(outputs[a][i],outputs[b][i]) for i in FIDS if i not in changed)
    windows={n:score(ids,sharp,depth,position,orient,outputs) for n,ids in WINDOWS.items()}
    prior={}
    for current,k in (("CS","fine_s"),("CC","fine_plan")):
        old=previous["metrics"][k];now=windows["secondary"]["methods"][current]
        prior[current]=dict(equal_output_sha=old["output_sha256"]==now["output_sha256"],previous_sha=old["output_sha256"],
                            current_sha=now["output_sha256"],epe_delta_px=now["epe_px192"]-old["epe_px192"],
                            full_delta_db=now["psnr_full_db"]-old["psnr_full_db"])
        assert previous["source_camera_sha256"]==file_sha(v/"photon-rgb.npz") and old["eligible"]==windows["secondary"]["eligible"]
    return dict(case=name,wire=state["witness"],actual_at_36=expected,shadow_at_36=shutter["sensor_shadow_ms"],
            raw_replays=rawproof,changed_history_frames=changed,history=histories,guidance=guidance_hash,
            exact_native_anchor=anchor_live,unique_forward_calls=calls,previous_actual_pre_C_outputs=prior,windows=windows)

def summarize(rows):
    tables={}
    for win in WINDOWS:
        def avg(group):
            return {a:{m:float(np.mean([r["windows"][win]["methods"][a][m] for r in group])) for m in METRICS} for a in CELLS}
        groups={s:avg([r for r in rows if r["case"].startswith(s)]) for s in ("fork-01","fork-02","fork-03")}
        pooled={k:{m:float(np.mean([g[k][m] for g in groups.values()])) for m in METRICS} for k in CELLS}
        def contrasts(cells):
            def diff(a,b):
                return {m:(-1 if m=="epe_px192" else 1)*(cells[a][m]-cells[b][m]) for m in METRICS}
            contrasts={s:diff(a,b) for s,a,b in (("pre_only","CS","SS"),("post_only","SC","SS"),("joint","CC","SS"),("pre_given_post_C","CC","SC"),("post_given_pre_C","CC","CS"),("joint_vs_photon_s","CC","photon_s"),("SS_vs_photon_s","SS","photon_s"))}
            for m in METRICS:
                x=contrasts["joint"][m]-contrasts["pre_only"][m]-contrasts["post_only"][m]
                contrasts.setdefault("interaction",{})[m]=x
                assert abs((contrasts["pre_given_post_C"][m]-contrasts["pre_only"][m])-x)<1e-12
                contrasts.setdefault("main_pre",{})[m]=(contrasts["pre_only"][m]+contrasts["pre_given_post_C"][m])/2
                contrasts.setdefault("main_post",{})[m]=(contrasts["post_only"][m]+contrasts["post_given_pre_C"][m])/2
                assert abs(contrasts["main_pre"][m]+contrasts["main_post"][m]-contrasts["joint"][m])<1e-12
            return contrasts
        delta=contrasts(pooled)
        gates={k:dict(epe=v["epe_px192"]>=.02,retention=v["retention"]>=-.03,full=v["psnr_full_db"]>=-.1,crop8=v["psnr_crop8_db"]>=-.1) for k,v in delta.items() if k in ("pre_only","post_only","joint","joint_vs_photon_s","SS_vs_photon_s")}
        tables[win]=dict(metrics=pooled,contrasts=delta,gates={k:dict(**g,passed=all(g.values())) for k,g in gates.items()},per_seed={s:dict(metrics=g,contrasts=contrasts(g)) for s,g in groups.items()},eligible=sum(r["windows"][win]["eligible"] for r in rows),absolute_retained={k:sum(r["windows"][win]["methods"][k]["retained"] for r in rows) for k in CELLS})
    return tables

def main():
    subprocess.run(["sha256sum","--quiet","-c","registration.sha256"],cwd=ROOT,check=True)
    assert file_sha(FINE/"photon-shared.pt")==WEIGHT
    heads={}
    for mode in ("issued","preview60"):
        with np.load(frozen.PREVIEW/("head-"+mode+".npz")) as f:heads[mode]={k:f[k] for k in f}
    prior={r["clip"]:r for r in read(FINE/"evaluation.json")["cases"]}
    weights=frozen.load_network(FINE/"photon-shared.pt");grid=frozen.rays()
    out=ROOT/"cases";out.mkdir(exist_ok=True);records=[]
    for seed in ("fork-01","fork-02","fork-03"):
        for branch in ("positive","negative","hold"):
            name=seed+"-"+branch
            with tempfile.TemporaryDirectory() as tmp:r=run_case(name,weights,heads,grid,tmp,prior[name])
            save(out/(name+".json"),r);records.append(r);print(name,r["actual_at_36"],r["exact_native_anchor"],flush=True)
    save(ROOT/"results.json",dict(windows=summarize(records),independent_seeds=3,cases=9,scored_unique_route_frames=162,
         actual_clean_plus_noisy_replays=sum(sum(x["native_observed"] for x in r["raw_replays"]) for r in records),
         counterfactual_replays=sum(sum(not x["native_observed"] for x in r["raw_replays"]) for r in records),
         checked_native_photon_s=sum(r["exact_native_anchor"] for r in records),
         old_secondary_window_matched_SHA=sum(sum(c["equal_output_sha"] for c in r["previous_actual_pre_C_outputs"].values()) for r in records),
         weights_sha256=WEIGHT,cpu_affinity=sorted(os.sched_getaffinity(0))))
if __name__=="__main__":main()
