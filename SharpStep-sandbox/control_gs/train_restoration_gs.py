"""Fit the fixed-budget GS networks on training trajectories only."""
import hashlib
import json
from time import perf_counter

import numpy as np
import torch

from restoration_gs import (ARCHIVE, CORPUS, HEIGHT, RUN, WIDTH, fit_body, gs_fields,
                            load_network, load_poses, rays, rgb_history, row_batch, verify_fields)
from train_hybrid import gradient_error


def main():
    torch.set_num_threads(3)
    torch.manual_seed(40217)
    rng = np.random.default_rng(40217)
    clips = [r["clip_id"] for r in json.loads((CORPUS/"design.json").read_text())["clips"] if r["split"] == "train"]
    assert len(clips) == 40
    geometry_difference = verify_fields()
    fit_body(clips)
    steps, batch, patch = 800, 4, 56
    n = steps*batch
    allocation = rng.permutation(np.repeat(np.arange(len(clips)), n // len(clips)))
    indices = rng.integers(0,150,n)
    ys = rng.integers(0,HEIGHT-patch+1,n)
    xs = rng.integers(0,WIDTH-patch+1,n)
    video = np.empty((n,9,patch,patch), np.uint8)
    truth = np.empty((n,3,patch,patch), np.uint8)
    fields = np.empty((n,7,patch,patch), np.float32)
    arms = ("zero","body","S_joint","C_joint")
    started = perf_counter()
    for j, clip in enumerate(clips):
        poses = load_poses(clip,False)[0]
        with np.load(CORPUS / "frames" / f"{clip}.npz") as data:
            raw, target = data["blur_20ms"], data["target"]
        for slot in np.flatnonzero(allocation == j):
            k, y, x = indices[slot], ys[slot], xs[slot]
            video[slot] = rgb_history(raw, k, y,x,patch,patch)
            truth[slot] = target[k,y:y+patch,x:x+patch].transpose(2,0,1)
            arm = arms[(slot//batch) % len(arms)]
            motion = None if arm == "zero" else poses[arm][k]
            fields[slot] = gs_fields(motion, rays(y,x,patch,patch))
    timing = {"prepare":perf_counter()-started}
    logs = {}
    for name in ("rgb","shared"):
        net = load_network(ARCHIVE).train()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=.01)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=2e-5)
        zero = torch.zeros(batch, 7,patch,patch)
        history = []
        started = perf_counter()
        for i in range(steps):
            s = slice(i*batch,(i+1)*batch)
            v = torch.from_numpy(video[s]).float().div_(255).contiguous(memory_format=torch.channels_last)
            t = torch.from_numpy(truth[s]).float().div_(255)
            f = torch.from_numpy(fields[s]) if name == "shared" else zero
            opt.zero_grad(set_to_none=True)
            output = net(v, f, row_batch(ys[s],patch,HEIGHT,"cpu"))
            loss = ((output-t).square()+1e-6).sqrt().mean() + .15*gradient_error(output,t).mean()
            loss.backward()
            opt.step()
            decay.step()
            history.append(loss.item())
        timing[name] = perf_counter()-started
        logs[name] = history
        torch.save(dict(state=net.eval().state_dict(),mode="guided_kinematic_sensor_residual",training_arm=name,
                        training_steps=steps), RUN/f"{name}.pt")
        print(name, "seconds",round(timing[name],2),"last 50 loss",np.mean(history[-50:]),flush=True)
    out = dict(clips=clips, loss=logs,wall_time_s=timing, torch=torch.__version__, threads=torch.get_num_threads(),
               source_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
               actual_parameter_count=sum(p.numel() for p in net.parameters()),
               guided_specialization_max_abs_per_channel=geometry_difference)
    (RUN/"training.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    main()
