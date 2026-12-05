"""Causal recurrence on delivered sensor-Photon frames. No geometric inputs."""
import cv2
import numpy as np

WIDTH, HEIGHT = 384, 216
HY, HX = np.indices((HEIGHT // 2, WIDTH // 2), dtype='f4')
Y, X = np.indices((HEIGHT, WIDTH), dtype='f4')
KERNEL = np.ones((3, 3), 'u1')


class RecursivePhoton:
    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.previous_gray = None
        self.previous_output = None

    def restore(self, current, allow_previous=True):
        gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
        half = cv2.resize(gray, (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_AREA)
        if self.previous_gray is None or not allow_previous:
            result = current
        else:
            forward = self.dis.calc(half, self.previous_gray, None)
            backward = self.dis.calc(self.previous_gray, half, None)
            hx, hy = HX + forward[:, :, 0], HY + forward[:, :, 1]
            roundtrip = forward + cv2.remap(backward, hx, hy, cv2.INTER_LINEAR)
            valid = ((hx >= 0) & (hx < WIDTH // 2 - 1) & (hy >= 0) &
                     (hy < HEIGHT // 2 - 1) & (np.sum(roundtrip * roundtrip, axis=2) <= 1))
            valid = cv2.erode(valid.astype('u1'), KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            full_valid = cv2.resize(valid, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
            flow = cv2.resize(forward, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR) * 2
            x, y = X + flow[:, :, 0], Y + flow[:, :, 1]
            full_valid &= (x >= 0) & (x < WIDTH - 1) & (y >= 0) & (y < HEIGHT - 1)
            donor = cv2.remap(self.previous_output, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            cur = current.astype('f4')
            delta = donor.astype('f4') - cur
            low = cv2.GaussianBlur(delta, (3, 3), 0)
            difference = (np.abs(low[:, :, 0]) + np.abs(low[:, :, 1]) + np.abs(low[:, :, 2])) / 3
            weight = (0.60 * full_valid * np.clip(1 - difference / 18, 0, 1))[:, :, None]
            result = np.clip(np.rint(cur + weight * (0.25 * delta + 0.75 * low)), 0, 255).astype('u1')
        self.previous_gray = half
        self.previous_output = result
        return result
