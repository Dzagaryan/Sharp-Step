from pathlib import Path
import copy
import hashlib
import json
import os
import pickle
import time
import numpy as np
from scipy.spatial.transform import Rotation
from fit_models import HERE, HORIZ, GROUPS, load, old, parts, optics, pixel_metric, rotations


def interval(values, blocks):
    k = np.unique(blocks)
    weights = np.random.default_rng(595544).multinomial(len(k),np.full(len(k),1/len(k)),24000)
    total = np.array([np.nansum(values[blocks==i]) for i in k])
    count = np.array([np.isfinite(values[blocks==i]).sum() for i in k])
    sums, ns = weights@total, weights@count
    dist = sums[ns>0]/ns[ns>0]
    return {"mean": float(total.sum()/count.sum()), "ci": np.quantile(dist,[.025,.975]).tolist(),
            "positive_blocks":int(np.sum(total>0)), "blocks":int(np.sum(count>0)), "windows":int(count.sum())}


def before(data, timestamp):
    out = {}
    cutoff = timestamp-.0025
    for clock, fields in (("it",("iv",)),("ct",("cmd",)),("st",("legs",))):
        n = np.searchsorted(data[clock],cutoff,"right")
        for key in (clock,*fields):
            out[key] = data[key][:n]
    for g in ("low_cmd","low_state","controller","sport"):
        n = np.searchsorted(data[g]["t"],cutoff,"right")
        out[g] = {k:v[:n] for k,v in data[g].items()}
    out["change_ids"] = data["change_ids"][data["change_ids"]<len(out["ct"])]
    return out


def main():
    os.sched_setaffinity(0,{9,11})
    frozen = json.loads((HERE/"frozen.json").read_text())
    content = (HERE/"models.pkl").read_bytes()
    assert hashlib.sha256(content).hexdigest()==frozen["sha256"]
    assert all(hashlib.sha256((HERE/k).read_bytes()).hexdigest()==v for k,v in frozen["files"].items())
    models = pickle.loads(content)
    data, K = load()
    report = {}
    keep = {}
    opt = {h:optics("test",h,K) for h in HORIZ}
    times, blocks = opt[50][:2]
    arms, info = parts(data,times)
    assert np.all(info["max_stamp"]<=times-.0025)
    checks = np.unique(np.linspace(0,len(times)-1,37).astype(int))
    for j in checks:
        prefix,_ = parts(before(data,times[j]),times[j:j+1])
        for g in GROUPS:
            np.testing.assert_array_equal(prefix[g],arms[g][j:j+1])
    rot = rotations(models,data,arms,info,times)
    for h in HORIZ:
        selected = {name:tuple(key) for name,key in frozen["selection"][str(h)].items()}
        selected.update(legacy_motor=("legs","legacy",0.), legacy_sensor=("original","legacy",0.))
        for arm, peer in (("legs","previous"),("all_own","wheel_packet"),("one_packet","previous")):
            g,t,p = selected[arm]
            if (peer,t) in rot[h]:
                selected[arm+"_matched_control"]=(peer,t,p)
        # Reproduce the previously specified causal switch under the ordinary predictor and all-input group.
        px, headings = {}, {}
        truth = old.actual(data,times,h)
        for name,(g,t,p) in selected.items():
            angles = rot[h][g,t]
            px[name] = pixel_metric(opt[h],angles,K,p)
            headings[name] = (Rotation.from_rotvec(truth).inv()*Rotation.from_rotvec(angles)).magnitude()*180/np.pi
        recent = info["age"] <= .020
        for g in ("legs","all"):
            px[g+"_recent"] = np.where(recent,px[g],px["previous"])
            headings[g+"_recent"] = np.where(recent,headings[g],headings["previous"])
        pairs = [("instruments","original"),("previous","instruments"),("legs","previous"),("all","wheel_packet"),
                 ("legs","original"),("legs_recent","previous"),("all_recent","previous"),("wheel_packet","previous"),
                 ("one_packet","previous"),("legs","one_packet"),("legacy_motor","legacy_sensor"),
                 ("leg_neural","previous_neural"),("all_own","wheel_packet_own")]
        for g in ("legs","all_own","one_packet"):
            if g+"_matched_control" in px:
                pairs.append((g,g+"_matched_control"))
        effects = {}
        for candidate,peer in pairs:
            delta = px[peer]-px[candidate]
            entry = {"pixels":interval(delta,blocks),"degrees":interval(headings[peer]-headings[candidate],blocks)}
            for subset,mask in (("recent",recent),("held",~recent),("different_last_msg",info["changed_last_message"])):
                if mask.any() and np.isfinite(delta[mask]).any():
                    entry[subset]=interval(delta[mask],blocks[mask])
            effects[candidate+"_vs_"+peer] = entry
        report[h] = {"n":len(times),"points":len(opt[h][-1]),"pixel_error":{k:interval(v,blocks) for k,v in px.items()},
                     "angle_deg":{k:interval(v,blocks) for k,v in headings.items()},"contrast":effects,"selection":selected}
        for name,v in px.items():
            keep[str(h)+"_"+name] = v
    df = data["low_cmd"]
    event = data["change_ids"]
    idx = np.searchsorted(df["t"],times-.0025,side="right")-1
    old_event = event[np.searchsorted(event,idx,side="right")-2]
    sensor_info = {"sample_coverage":len(times),"latest_pub_differs_from_preceding":int(info["changed_last_message"].sum()),
                   "numerically_updated_20ms":int((info["age"]<=.02).sum()),
                   "previous_distinct_median_ms":float(1000*np.median((times-.0025)-df["t"][old_event])),
                   "prefix_truncations_checked":len(checks),"frozen_sha256":frozen["sha256"]}
    np.savez_compressed(HERE/"traces.npz",times=times,blocks=blocks,age=info["age"],**keep)
    (HERE/"results.json").write_text(json.dumps({"input_audit":sensor_info,"results":report},indent=1,allow_nan=False)+"\n")
    for h,s in report.items():
        print(h, {k:round(s["contrast"][k]["pixels"]["mean"],4) for k in s["contrast"]},flush=True)


if __name__=="__main__":
    main()
