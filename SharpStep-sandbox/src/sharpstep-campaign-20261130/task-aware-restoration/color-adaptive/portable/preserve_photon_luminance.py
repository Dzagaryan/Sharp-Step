"""Combine a restored color image with exactly the LK luminance of Photon."""
import cv2
import numpy as np

def preserve_photon_luminance(restored_rgb, photon_rgb):
    if restored_rgb.shape != photon_rgb.shape or restored_rgb.ndim != 3 or restored_rgb.shape[-1] != 3:
        raise ValueError('Both inputs must be same-size H×W×3 RGB images')
    if restored_rgb.dtype != np.uint8 or photon_rgb.dtype != np.uint8:
        raise ValueError('Exact LK equivalence requires uint8 RGB inputs')
    gray = lambda img: cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    target = gray(photon_rgb)
    correction = target.astype(np.int16) - gray(restored_rgb)
    selected = np.clip(restored_rgb.astype(np.int16) + correction[:,:,None],0,255).astype(np.uint8)
    for _ in range(3):
        correction = target.astype(np.int16) - gray(selected)
        if not correction.any():
            return selected
        selected = np.clip(selected.astype(np.int16) + correction[:,:,None],0,255).astype(np.uint8)
    remaining = gray(selected) != target
    selected[remaining] = target[remaining,None]
    return selected

def restore_color(photon_rgb):
    """Fixed, causal RGB control using only the existing Photon output."""
    if photon_rgb.dtype != np.uint8 or photon_rgb.ndim != 3 or photon_rgb.shape[-1] != 3:
        raise ValueError('Expected a uint8 RGB Photon image')
    smooth = cv2.bilateralFilter(photon_rgb,7,12.,1.6,borderType=cv2.BORDER_REFLECT_101)
    return preserve_photon_luminance(smooth, photon_rgb)
