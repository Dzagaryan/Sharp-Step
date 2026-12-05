"""The frozen directional specialist in the existing bounded-latency worker and pipe protocol."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import compact_model
import importlib.util
spec = importlib.util.spec_from_file_location("shared_worker", here.parent / "worker.py")
shared_worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared_worker)
port = here.parents[1] / "student-restoration/heavy-specialist/portable"
sys.path.insert(0, str(port))
from adapter import CUTOFF, Specialist, enhance, strength
from reference import Student, as_rgb_array, as_rgb_tensor


class Decoder:
    def __init__(self, mode):
        self.mode = mode
        self.models = {}
        manifest = json.loads((port / "FROZEN.json").read_text())
        for name in (("inverse", "correct") if mode == "Gyro" else ("rgb_inverse",)):
            path = port / (name + ".pt")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["weight_sha256"][name]
            model = (Specialist() if name == "correct" else Student()).to(memory_format=torch.channels_last)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.models[name] = model.eval()

    @torch.inference_mode()
    def apply(self, raw, photon, guide):
        g = torch.from_numpy(np.ascontiguousarray(guide)).float().unsqueeze(0)
        normalized = ((g - 128) / 8).clamp(-4, 4).contiguous(memory_format=torch.channels_last)
        x, p = as_rgb_tensor(raw), as_rgb_tensor(photon)
        if self.mode == "RGB":
            return as_rgb_array(self.models["rgb_inverse"](x, p, torch.zeros_like(normalized)))
        prior = as_rgb_array(self.models["inverse"](x, p, normalized))
        return (enhance(self.models["correct"], raw, prior, guide, gate=False)
                if strength(guide) >= CUTOFF else prior)


if __name__ == "__main__":
    compact_model.Decoder = Decoder
    shared_worker.run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
