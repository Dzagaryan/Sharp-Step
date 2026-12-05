"""Single-frame inference for linear uint8 GS20 RGB and nominal 2500 e-/white."""
from pathlib import Path

import numpy as np

from experiment_noise import cal, ex, load_model, mix


class NoisyRGBRestorer:
    def __init__(self):
        self.net = load_model(Path(__file__).with_name("first_blind.pt"))
        self.zero = np.zeros((5, 6))

    def __call__(self, image):
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected a linear RGB uint8 image")
        photon = cal.base_rgb(image, True)
        return mix(photon, ex.restore(self.net, photon, self.zero, .02), .5)
