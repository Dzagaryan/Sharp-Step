"""Paired fine-tuning of the existing GS20 restorer with causal pose estimates."""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "trajectory-wiener-cnn-v1"
sys.path.insert(0, str(ARCHIVE))
import experiment as ex
import calibrated as cal
import transfer

SEEDS = (6119, 6120)
ARMS = ("exact", "mixed")
GUIDES = ("oracle", "S_joint", "C_joint")
STEPS = 250
THRESHOLD = json.loads((ARCHIVE / "training.json").read_text())["threshold"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_model(path):
    net = ex.Restorer()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def split_ids(split):
    clips = json.loads((ex.CORPUS / "design.json").read_text())["clips"]
    return [row["clip_id"] for row in clips if row["split"] == split]


def images(clip):
    with np.load(ex.CORPUS / "frames" / f"{clip}.npz") as z:
        return z["blur_20ms"], z["target"]


def training_bank():
    rng = np.random.default_rng(4912)
    raw, ref, guides, fast = [], [], [], []
    for clip in split_ids("train"):
        poses = ex.load_poses(clip, True)[0]
        frames, targets = images(clip)
        for i in range(0, len(frames), 3):
            xy = np.column_stack([rng.integers(0, size-ex.SIZE+1, 4)
                                  for size in (frames.shape[2], frames.shape[1])])
            center = xy + (ex.SIZE - 1) / 2
            guides.append(np.stack([ex.paths(poses[key][i], center) for key in GUIDES], axis=1))
            rapid = ex.extent(poses["oracle"][i]) >= THRESHOLD
            for x, y in xy:
                raw.append(frames[i, y:y+ex.SIZE, x:x+ex.SIZE].copy())
                ref.append(targets[i, y:y+ex.SIZE, x:x+ex.SIZE].copy())
                fast.append(rapid)
    return np.stack(raw), np.stack(ref), np.concatenate(guides), np.flatnonzero(fast)


def train():
    raw, ref, guide, fast = training_bank()
    assert len(raw) == 8000 and guide.shape == (len(raw), 3, 9, 2)
    losses = {}
    for seed in SEEDS:
        for arm in ARMS:
            net = load_model(ARCHIVE / "rapid.pt").train()
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            opt = torch.optim.Adam(net.parameters(), lr=0.0004)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0001)
            history = []
            for step in range(STEPS):
                ix = rng.integers(0, len(raw), ex.BATCH)
                ix[:ex.BATCH//2] = rng.choice(fast, ex.BATCH//2)
                source = rng.integers(0, len(GUIDES), ex.BATCH)
                if arm == "exact":
                    source.fill(0)
                x, y = ex.inputs(raw[ix]), ex.inputs(ref[ix])
                use_noise = torch.rand(ex.BATCH, 1, 1, 1) < 1/3
                budget = 1000 + 2000 * torch.rand(ex.BATCH, 1, 1, 1)
                noisy = (torch.poisson(x * budget) + 3 * torch.randn_like(x)) / budget
                x = torch.where(use_noise, (noisy*255).round().clamp(0,255)/255, x)
                noise = (use_noise / budget.sqrt()).reshape(ex.BATCH, 1, 1)
                pred = net(x, torch.from_numpy(guide[ix, source]), noise)
                d = (pred-y)[:, :, ex.MARGIN:-ex.MARGIN, ex.MARGIN:-ex.MARGIN]
                loss = d.square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                history.append(loss.item())
            tag = f"{arm}-{seed}"
            torch.save(net.eval().state_dict(), HERE / f"{tag}.pt")
            losses[tag] = [np.mean(history[:50]), np.mean(history[-50:])]
            print("trained", tag, losses[tag], flush=True)
    write_json(HERE / "train.json", dict(patches=len(raw), fast=len(fast), losses=losses))


def networks():
    return {tag: load_model(HERE / f"{tag}.pt")
            for tag in (f"{arm}-{seed}" for arm in ARMS for seed in SEEDS)}


def calibrate():
    # Mirror calibrated.fit, with its seed, VAL split, feature order and weighting.
    nets = networks()
    samples = {tag: [[], [], []] for tag in nets}
    rng = np.random.default_rng(611)
    for clip in split_ids("validation"):
        poses = ex.load_poses(clip, True)[0]
        frames, refs = images(clip)
        for k, i in enumerate(range(2, 150, 3)):
            ps = [poses[g][i] for g in GUIDES] + [poses["oracle"][(i+75)%150]]
            for noisy in (False, True):
                img = frames[i]
                if noisy:
                    img = np.clip(np.rint((rng.poisson(img.astype("f4")*2500/255)
                                           + rng.normal(0,3,img.shape))*255/2500),0,255).astype("u1")
                ix = rng.choice(84,24,replace=False)
                xy, tiles = cal.tiles(img)
                base = cal.core(cal.tiles(cal.base_rgb(img,noisy))[1][ix]).astype("f4")
                target = cal.core(cal.tiles(refs[i])[1][ix]).astype("f4")
                for tag, net in nets.items():
                    out, tr = cal.proposal(net, tiles[ix], xy[ix], ps[k%4], noisy)
                    d = out-base
                    energy = np.mean(d*d, axis=(1,2,3))
                    alpha = np.mean(d*(target-base), axis=(1,2,3))/(energy+1e-8)
                    for arr, v in zip(samples[tag], (cal.characteristics(base,d,tr,noisy),alpha,energy)):
                        arr.append(v)
        print("calibration data", clip, flush=True)
    fitted = {}
    for tag, groups in samples.items():
        x, y, w = map(np.concatenate, groups)
        reg = HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=4,
                                            random_state=611,early_stopping=False)
        fitted[tag] = reg.fit(x, np.clip(y,-2,3), sample_weight=w/(w.mean()+1e-8))
    with (HERE / "strength.pkl").open("wb") as out:
        pickle.dump(fitted, out)


def cases(domain):
    if domain == "ordinary":
        for clip in split_ids("test"):
            poses = ex.load_poses(clip, True)[0]
            frames, refs = images(clip)
            for i in range(5, 150, 10):
                yield clip, clip, i, frames[i], refs[i], [poses[g][i] for g in GUIDES], frames[i]
    else:
        for group, clip, i, _, img, ref, truth, sensor, command, photon, _ in transfer.records():
            yield group, clip, i, img, ref, [truth, sensor, command], photon


def metrics(img, ref):
    d = img[8:-8,8:-8].astype("f8") - ref[8:-8,8:-8]
    return ex.metrics(img, ref) + [float(10*np.log10(255**2/np.mean(d*d)))]


def score(domain):
    nets = networks()
    with (HERE / "strength.pkl").open("rb") as src:
        regs = pickle.load(src)
    noisy = domain == "noisy"
    archive_file = "noisy-calibrated.json" if noisy else "test-calibrated.json"
    old = {(r.get("clip",r["route"]),r["frame"]): r
           for r in json.loads((ARCHIVE / archive_file).read_text())}
    frozen = load_model(ARCHIVE / "rapid.pt")
    rows = []
    for group, clip, i, img, ref, guides, base in cases(domain):
        original = old[clip,i]["metrics"]
        results = {key: original[key] for key in ("raw","rapid","sensor","command_sensor","cal_truth",
                                                    "cal_sensor","cal_command_sensor","cal_blind","rapid_blind")}
        results["base"] = metrics(base,ref)
        np.testing.assert_allclose(results["base"][:2], original["photon" if noisy else "raw"], atol=1e-9)
        if not rows:
            for name,p in zip(("rapid","sensor","command_sensor"),guides):
                np.testing.assert_allclose(ex.metrics(ex.restore(frozen,img,p,.02 if noisy else 0.),ref),
                                           original[name], atol=1e-9)
        for tag,net in nets.items():
            for g,p in zip(GUIDES,guides):
                results[f"{tag}/{g}"] = metrics(ex.restore(net,img,p,.02 if noisy else 0.),ref)
                results[f"{tag}/cal/{g}"] = metrics(cal.apply(net,regs[tag],img,p,noisy),ref)
        rows.append(dict(group=group, clip=clip, frame=i, fast=ex.extent(guides[0])>=THRESHOLD, metrics=results))
        if len(rows)%15 == 0:
            print(domain,len(rows),flush=True)
    assert len(rows) == (54 if noisy else 150) and len(old) == len(rows)
    write_json(HERE / f"{domain}-frames.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["train","calibrate","ordinary","noisy"])
    phase = parser.parse_args().phase
    if phase == "train":
        train()
    elif phase == "calibrate":
        calibrate()
    else:
        score(phase)
