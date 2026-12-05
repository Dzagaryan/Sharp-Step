"""Independent DeepGyro comparison with the registered noisy RGB and shutter cutoff."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"published-optics"))
import compare

IDS = compare.read(HERE/"design.json")["frame_ids"]
CLIPS = [c["clip_id"] for c in compare.read(HERE/"design.json")["clips"]]
DEST = HERE/"published"


def await_file(path):
    until = time.monotonic()+3600
    while not path.exists() and time.monotonic() < until:
        time.sleep(2)
    if not path.is_file():
        raise FileNotFoundError(path)


@torch.inference_mode()
def score_lane(lane):
    DEST.mkdir(exist_ok=True)
    compare.FRESH = HERE
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    net = compare.models(["gyro"])["gyro"]
    for key in CLIPS[lane::2]:
        dest = DEST/f"{key}.json"
        if dest.exists():
            continue
        frame_file = HERE/"frames"/f"{key}.npz"
        await_file(frame_file)
        with np.load(frame_file) as z:
            lookup = {int(f): j for j, f in enumerate(z["frame_id"])}
            take = [lookup[i] for i in IDS]
            imgs, refs = z["noisy"][take], z["sharp"][take]
        guides, counts = compare.calibration(key, IDS)
        records = []
        for i, img, target, guide, count in zip(IDS, imgs, refs, guides, counts):
            rgb = torch.from_numpy(img).permute(2,0,1).float()/255
            field = torch.from_numpy(guide).float()/255
            started = time.perf_counter()
            x = torch.cat([rgb, field], dim=0).unsqueeze(0).contiguous(memory_format=torch.channels_last)
            y = net(x)[0].permute(1,2,0).numpy()
            assert np.isfinite(y).all()
            estimate = np.rint(255*np.clip(y,0,1)).astype("u1")
            elapsed = (time.perf_counter()-started)*1000
            records.append(dict(frame=i, samples=int(count), service_ms=elapsed,
                                **compare.rgb_metrics(estimate, target)))
        compare.save(dest, records)
        print("published", key, flush=True)


def summarize():
    rows = {}
    for key in CLIPS:
        await_file(HERE/"scores"/f"{key}.json")
        await_file(DEST/f"{key}.json")
        old = compare.read(HERE/"scores"/f"{key}.json")
        pub = compare.read(DEST/f"{key}.json")
        assert [r["frame"] for r in old] == [r["frame"] for r in pub] == IDS
        groups = {m: [r["metrics"][m] for r in old] for m in ("first_blind", "first_C", "first_S", "photon")}
        groups["deepgyro"] = pub
        rows[key] = {}
        for method, obs in groups.items():
            summary = {m: np.mean([r[m] for r in obs]) for m in ("psnr", "ssim", "crop8")}
            summary["pooled_psnr"] = 10*np.log10(255**2*sum(r["n"] for r in obs)/sum(r["sse"] for r in obs))
            rows[key][method] = summary
    results = {}
    for method in ("first_blind", "first_C", "first_S", "photon"):
        results[method] = {}
        for m in rows[CLIPS[0]][method]:
            d = np.asarray([g[method][m] - g["deepgyro"][m] for g in rows.values()])
            h = t.ppf(.975, len(d)-1)*d.std(ddof=1)/len(d)**.5
            results[method][m] = dict(delta=d.mean(), ci95=[d.mean()-h, d.mean()+h])
    compare.save(HERE/"published-results.json", dict(routes=rows, contrasts_to_deepgyro=results))


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        summarize()
    else:
        score_lane(int(sys.argv[1]))
