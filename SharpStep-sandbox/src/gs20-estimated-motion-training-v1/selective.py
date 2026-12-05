"""Learn a causal bypass threshold on validation for each calibrated candidate."""
import argparse
import json
import pickle
import numpy as np
from study import ARCHIVE, HERE, SEEDS, cal, ex, images, load_model, metrics, networks, split_ids, write_json
from paired_summary import pairs
from restore_selective import mean_rgb_change

GRID = (-1, 0, .125, .25, .5, 1, 2, 4, 8, 16, 256)
CANDIDATES = ("command", "sensor", "blind", "old_command")


def run(test_only=False):
    nets = networks()
    old = {tag:load_model(ARCHIVE/f"{tag}.pt") for tag in ("rapid","blind")}
    with (HERE/"strength.pkl").open("rb") as f:
        regs = pickle.load(f)
    with (ARCHIVE/"strength.pkl").open("rb") as f:
        old_regs = pickle.load(f)
    threshold, validation = {}, {}
    if test_only:
        threshold = json.loads((HERE/"gate-validation.json").read_text())["threshold"]
    for split in (("test",) if test_only else ("validation", "test")):
        rows = []
        for clip in split_ids(split):
            frames, refs = images(clip)
            poses = ex.load_poses(clip,True)[0]
            for i in range(5,len(frames),10):
                img = frames[i]
                change = mean_rgb_change(img,frames[i-1]) if i else 0.
                scores = {"base":metrics(img,refs[i])}
                for k,src in (("command","C_joint"),("sensor","S_joint")):
                    scores[k] = np.mean([metrics(cal.apply(nets[f"mixed-{s}"],regs[f"mixed-{s}"],
                                            img,poses[src][i],False),refs[i]) for s in SEEDS], axis=0).tolist()
                for k,src,p in (("blind","blind",np.zeros((5,6))),("old_command","rapid",poses["C_joint"][i])):
                    scores[k] = metrics(cal.apply(old[src],old_regs[src],img,p,False),refs[i])
                rows.append(dict(group=clip,frame=i,change=change,metrics=scores))
        assert len(rows) == 150
        if split == "validation":
            for k in CANDIDATES:
                sweep = [float(np.mean([r["metrics"][k if r["change"]>v else "base"][0] for r in rows])) for v in GRID]
                threshold[k] = max(zip(sweep,GRID))[1]
                validation[k] = sweep
            write_json(HERE/"gate-validation.json",dict(grid=GRID,psnr=validation,threshold=threshold))
            print("frozen thresholds",threshold,flush=True)
        for r in rows:
            for k in CANDIDATES:
                r["metrics"]["select_"+k] = r["metrics"][k if r["change"]>threshold[k] else "base"]
        write_json(HERE/f"gate-{split}-frames.json",rows)
    summarize_gate(rows,threshold)


def summarize_gate(rows,threshold):
    contrasts = {k:pairs(rows,["select_command"],[k]) for k in
                 ("base","command","select_sensor","select_blind","select_old_command")}
    contrasts["sensor_vs_base"] = pairs(rows,["select_sensor"],["base"])
    contrasts["blind_vs_base"] = pairs(rows,["select_blind"],["base"])
    for source in ("command","sensor"):
        for r in rows:
            for k in ("sensor","command"):
                r["metrics"]["common_"+k] = r["metrics"][k if r["change"]>threshold[source] else "base"]
        contrasts["command_vs_sensor_at_"+source+"_threshold"] = pairs(rows,["common_command"],["common_sensor"])
    by_route = {}
    for clip in split_ids("test"):
        subset = [r for r in rows if r["group"]==clip]
        by_route[clip] = dict(corrected=sum(r["change"]>threshold["command"] for r in subset),
                              psnr_gain=float(np.mean([r["metrics"]["select_command"][0]-r["metrics"]["base"][0]
                                                       for r in subset])))
    write_json(HERE/"gate-results.json",dict(contrasts=contrasts,routes=by_route,
                                             corrected={k:sum(r["change"]>threshold[k] for r in rows) for k in CANDIDATES}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-only", action="store_true", help="reuse thresholds already fitted on validation")
    run(parser.parse_args().test_only)
