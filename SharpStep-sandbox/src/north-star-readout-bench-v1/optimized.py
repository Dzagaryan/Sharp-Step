"""Drop-in 5x5 Photon estimator for a uint8 RGB and unchanged photon budget."""
import ctypes
from pathlib import Path
import cv2
import numpy as np

lib = ctypes.CDLL(str(Path(__file__).with_name("filter.so")))
ptr = np.ctypeslib.ndpointer
u8 = ptr("u1", 3, flags="C_CONTIGUOUS")
f32 = ptr("f4", 3, flags="C_CONTIGUOUS")
lib.finish.argtypes = [u8, f32, f32, ctypes.c_float, ctypes.c_float, u8, ctypes.c_int]
lib.columns.argtypes = [u8, ctypes.c_float, ctypes.c_float, u8, ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.finish.restype = lib.columns.restype = None


def filter_image(raw, light, ms, mode):
    assert raw.dtype == np.uint8 and raw.ndim == 3 and raw.shape[2] == 3 and ms > 0 and light > 0
    scale = 255. / (light * ms / 8.)
    read = 9. * scale**2
    out = np.empty_like(raw)
    if mode.startswith("columns"):
        lib.columns(raw, scale, read, out, *raw.shape[:2], int(mode=="columns_exact"))
    else:
        if mode == "fused":
            x = raw.astype("f4")
            mean = cv2.blur(x, (5, 5), borderType=cv2.BORDER_REFLECT101)
            second = cv2.blur(x*x, (5, 5), borderType=cv2.BORDER_REFLECT101)
        elif mode == "box":
            mean = cv2.boxFilter(raw, cv2.CV_32F, (5,5), borderType=cv2.BORDER_REFLECT101)
            second = cv2.sqrBoxFilter(raw, cv2.CV_32F, (5,5), borderType=cv2.BORDER_REFLECT101)
        else:
            raise ValueError(mode)
        lib.finish(raw, mean, second, scale, read, out, raw.size)
    return out


def filter_rgb_exact(raw, light, exposure_ms):
    """Return the tested Wiener estimate using the same signature as photon_restore.filter_rgb."""
    if raw.shape != (216, 384, 3) or not raw.flags.c_contiguous:
        from photon_restore import filter_rgb
        return filter_rgb(raw, light, exposure_ms)
    return filter_image(raw, light, exposure_ms, "columns_exact")
