"""Measure restored-to-sharp displacement on reference-selected image landmarks."""

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, uniform_filter


PATCH_RADIUS = 4
TILE = (18, 24)
MAX_SHIFT = 2.5


class NoObservableLandmarks(ValueError):
    """The fixed reference-only detector cannot define displacement for this frame."""


def luminance(rgb):
    return np.asarray(rgb, dtype=np.float64).mean(axis=-1)


class LandmarkReference:
    """Photometrically normalized subpixel tracking on the same patches for every method."""

    def __init__(self, sharp, visible):
        reference = luminance(sharp)
        height, width = reference.shape
        gy, gx = np.gradient(reference)
        window = 2 * PATCH_RADIUS + 1
        a, b, d = (uniform_filter(field, window) for field in (gx * gx, gx * gy, gy * gy))
        strength = (a + d - np.hypot(a - d, 2 * b)) / 2
        full_patch = uniform_filter(visible.astype(float), window) > .999
        strength = np.where(full_patch, strength, 0)
        border = PATCH_RADIUS + int(np.ceil(MAX_SHIFT)) + 2
        centers = []
        for y in range(border, height - border, TILE[0]):
            for x in range(border, width - border, TILE[1]):
                region = strength[y:min(y + TILE[0], height - border), x:min(x + TILE[1], width - border)]
                dy, dx = np.unravel_index(region.argmax(), region.shape)
                if region[dy, dx] > .00002:
                    centers.append((y + dy, x + dx))
        if not centers:
            raise NoObservableLandmarks("No observable two-dimensional landmarks")
        self.centers = np.asarray(centers)
        offsets = np.arange(-PATCH_RADIUS, PATCH_RADIUS + 1)
        oy, ox = np.meshgrid(offsets, offsets, indexing="ij")
        self.sample_y = self.centers[:, :1] + oy.ravel()
        self.sample_x = self.centers[:, 1:] + ox.ravel()
        self.weights = np.exp(-(ox.ravel() ** 2 + oy.ravel() ** 2) / 12)
        self.weights /= self.weights.sum()
        patch = reference[self.sample_y, self.sample_x]
        self.template = patch - (patch * self.weights).sum(axis=1, keepdims=True)
        self.energy = (self.template ** 2 * self.weights).sum(axis=1, keepdims=True)

    def remove_photometric(self, values):
        mean = (values * self.weights).sum(axis=1, keepdims=True)
        contrast = (values * self.weights * self.template).sum(axis=1, keepdims=True) / self.energy
        return values - mean - contrast * self.template

    def displacements(self, output):
        coefficient = spline_filter(luminance(output), order=3, mode="mirror")
        shift = np.zeros((len(self.centers), 2))

        def sample(y, x):
            return map_coordinates(coefficient, (y, x), order=3, mode="mirror", prefilter=False)

        for _ in range(6):
            y = self.sample_y + shift[:, :1]
            x = self.sample_x + shift[:, 1:]
            residual = self.remove_photometric(sample(y, x))
            dy = self.remove_photometric((sample(y + .25, x) - sample(y - .25, x)) / .5)
            dx = self.remove_photometric((sample(y, x + .25) - sample(y, x - .25)) / .5)
            a = (dy * dy * self.weights).sum(axis=1) + 1e-10
            b = (dx * dy * self.weights).sum(axis=1)
            d = (dx * dx * self.weights).sum(axis=1) + 1e-10
            vy = (dy * residual * self.weights).sum(axis=1)
            vx = (dx * residual * self.weights).sum(axis=1)
            determinant = np.maximum(a * d - b * b, 1e-20)
            update = np.column_stack((d * vy - b * vx, a * vx - b * vy)) / determinant[:, None]
            shift = (shift - update.clip(-.6, .6)).clip(-MAX_SHIFT, MAX_SHIFT)
        return shift

    def median_error(self, output):
        return float(np.median(np.linalg.norm(self.displacements(output), axis=1)))


def sharpness_error(output, sharp):
    difference = luminance(output) - luminance(sharp)
    return float((np.abs(np.diff(difference, axis=0)).mean() + np.abs(np.diff(difference, axis=1)).mean()) / 2)
