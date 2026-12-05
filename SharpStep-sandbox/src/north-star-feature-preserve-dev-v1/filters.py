"""Noise-aware local filtering of linear 8-bit RGB from a calibrated exposure."""
import cv2
import numpy as np

LUMA = np.array([.299, .587, .114], dtype=np.float32)
BORDER = cv2.BORDER_REFLECT101


def wiener3(raw, light, ms):
    x = raw.astype(np.float32)
    mean = cv2.blur(x, (3, 3), borderType=BORDER)
    variance = np.maximum(cv2.blur(x * x, (3, 3), borderType=BORDER) - mean * mean, 0.)
    scale = 255. / (light * ms / 8.)
    noise = mean * scale + 9. * scale ** 2
    w = 1. - np.minimum(1., noise / np.maximum(variance, 1.e-4))
    return np.rint(np.clip(mean + w * (x - mean), 0, 255)).astype(np.uint8)


def preserve_corners(raw, wiener5, light, ms):
    x = raw.astype(np.float32)
    y = cv2.transform(x, LUMA.reshape(1, 3))
    dx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3, scale=1./8., borderType=BORDER)
    dy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3, scale=1./8., borderType=BORDER)
    xx = cv2.blur(dx * dx, (5, 5), borderType=BORDER)
    yy = cv2.blur(dy * dy, (5, 5), borderType=BORDER)
    xy = cv2.blur(dx * dy, (5, 5), borderType=BORDER)
    eigen_min = .5 * (xx + yy - np.sqrt((xx - yy) ** 2 + 4 * xy ** 2))
    scale = 255. / (light * ms / 8.)
    mean = cv2.blur(x, (5, 5), borderType=BORDER)
    noise_rgb = mean * scale + 9. * scale ** 2
    grad_noise = (12./64.) * cv2.transform(noise_rgb, (LUMA ** 2).reshape(1, 3))
    fraction = np.clip((eigen_min / np.maximum(grad_noise, 1.e-6) - 1.) / 3., 0., 1.)
    reference = wiener5.astype(np.float32)
    return np.rint(reference + fraction[..., None] * (x - reference)).astype(np.uint8)
