"""Paired numerical check of three exported-precision CPU paths against the released processor."""
from pathlib import Path

import json
import sys
import cv2
import numpy as np
import torch

from camera import Camera, OpenCVGraph, as_rgb
from export import CameraGraph, FastRestore, Fixed, HERE, TRAIN
sys.path.insert(0, str(TRAIN))
from raw_camera.runtime import RawCamera


class HalfTorch:
    def __init__(self):
        model = FastRestore().eval()
        model.load_state_dict(torch.load(TRAIN / "weights/train/y.pt", map_location="cpu", weights_only=True))
        self.model = CameraGraph(Fixed(model, "video")).eval().half().to(memory_format=torch.channels_last)

    @torch.inference_mode()
    def __call__(self, x, meta):
        value = self.model(torch.from_numpy(x).to(torch.float16, memory_format=torch.channels_last), torch.from_numpy(meta).half())
        return as_rgb(value.float().numpy())


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    design = json.loads((TRAIN / "design.json").read_text())
    reference = RawCamera()
    peers = {precision: Camera(OpenCVGraph(HERE / f"camera-{precision}.onnx")) for precision in ("fp32", "fp16")}
    peers["torch_half"] = Camera(HalfTorch())
    results = []
    for mission, label in design["folds"]["holdout"].items():
        for start in [design["test"][i] for i in (0, 5, 10)]:
            with np.load(TRAIN / "data/test" / mission / f"{start}.npz") as source:
                for light, ms in [(50, 20), (200, 12), (1000, 8)]:
                    reference.reset()
                    for obj in peers.values():
                        obj.reset()
                    for i, (raw, clean, clock) in enumerate(zip(source[f"raw_{light}"], source["sharp"], source["centers"])):
                        gold = reference.process(raw, clock, light, ms)
                        clean = clean.astype("f4")
                        mse = float(np.mean((gold - clean)**2))
                        for name, peer in peers.items():
                            rgb = peer.process(raw, clock, light, ms)
                            delta = np.abs(rgb.astype("i2") - gold)
                            m = float(np.mean((rgb - clean)**2))
                            results.append(dict(site=label, start=start, light=light, frame=i, name=name,
                                                different=int(np.count_nonzero(delta)), maximum=int(delta.max()),
                                                absolute_sum=int(delta.sum()), psnr_delta=float(10*np.log10(mse/m))))
    grouped = {}
    for name in peers:
        rows = [r for r in results if r["name"] == name]
        assert len(rows) == 432
        grouped[name] = dict(values=len(rows)*216*384*3, different=sum(r["different"] for r in rows),
                             max_lsb=max(r["maximum"] for r in rows),
                             mean_absolute_lsb=sum(r["absolute_sum"] for r in rows)/(len(rows)*216*384*3),
                             psnr_delta_by_light={l:float(np.mean([r["psnr_delta"] for r in rows if r["light"]==l])) for l in (50,200,1000)},
                             worst_frame_psnr_delta=min(r["psnr_delta"] for r in rows))
    (HERE / "frame-checks.json").write_text(json.dumps(results, separators=(",", ":"))+"\n")
    (HERE / "verification.json").write_text(json.dumps({"sites": design["folds"]["holdout"], "frames":432,
                    "opencv":cv2.__version__, "torch":str(torch.__version__), "backends":grouped}, indent=2)+"\n")
    assert all(r["max_lsb"] <= 1 for r in grouped.values())
    assert all(r["worst_frame_psnr_delta"] > -.01 for r in grouped.values())


if __name__ == "__main__":
    main()
