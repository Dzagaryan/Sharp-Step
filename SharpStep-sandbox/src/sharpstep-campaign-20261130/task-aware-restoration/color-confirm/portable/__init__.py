"""Causal full-RGB denoising for linear camera RGB. NumPy and OpenCV only."""
from .photon_filter import filter_rgb
from .preserve_photon_luminance import restore_color

def restore_rgb(raw_rgb, light=1000., exposure_ms=20.):
    """Return uint8 RGB with exactly the OpenCV grayscale of its Photon estimate.

    raw_rgb is a linear, black-level corrected, unsigned 8-bit RGB image.
    Photon budget at white = light * exposure_ms / 8. Read noise sigma = 3 e-.
    No prior frames, learned checkpoint, pose or motion inputs are required.
    """
    return restore_color(filter_rgb(raw_rgb,light,exposure_ms))
