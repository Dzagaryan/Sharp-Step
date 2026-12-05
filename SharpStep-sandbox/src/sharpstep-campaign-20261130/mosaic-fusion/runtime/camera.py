"""One causal RGGB12 frame in, one base and one registered RGB8 revision out."""

import ctypes
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
CFA = (
    HERE
    if (HERE / "raw_camera/weights.pt").is_file()
    else HERE.parents[1] / "cfa-restoration"
)
sys.path.insert(0, str(CFA))
from raw_camera.history import History, GRID
from raw_camera.mosaic import filter_planes, mhc, to8

W, H = 384, 216
SETTINGS = {(50, 20): (0.25, False), (200, 12): (0.25, False), (1000, 8): (0.60, True)}
LIB = ctypes.CDLL(str(HERE / "kernels.so"))
P = ctypes.c_void_p
for name, types in {
    "rotations": [P, P],
    "guide_diff": [P, P, P],
    "tolerance": [P, ctypes.c_double, P],
    "residual": [P] * 5,
    "confidence": [P] * 5,
    "rotation_confidence": [P] * 4,
    "weights": [P] * 5,
    "finish": [P] * 5 + [ctypes.c_int, ctypes.c_float, ctypes.c_int, P],
}.items():
    func = getattr(LIB, name)
    func.argtypes = types
    func.restype = None


def ptr(*xs):
    return [v.ctypes.data for v in xs]


def smooth(src, maps):
    return cv2.remap(src, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def quantized(coords):
    return cv2.convertMaps(coords, None, cv2.CV_16SC2)


def unpack(payload, fmt, black, white):
    if not (0 <= black < white <= 4095):
        raise ValueError("invalid RAW12 levels")
    if fmt == "u16le":
        q = np.frombuffer(payload, "<u2")
        if q.size != W * H or q.max() > 4095:
            raise ValueError("invalid unpacked RAW12")
    elif fmt == "csi2":
        a = np.frombuffer(payload, "u1")
        if a.size != W * H * 3 // 2:
            raise ValueError("invalid packed RAW12")
        a = a.reshape(-1, 3)
        q = np.empty(W * H, "u2")
        q[::2] = (a[:, 0].astype("u2") << 4) | (a[:, 2] & 15)
        q[1::2] = (a[:, 1].astype("u2") << 4) | (a[:, 2] >> 4)
    else:
        raise ValueError("unknown RAW12 encoding")
    return to8((q.reshape(H, W).astype("f4") - black) * (255.0 / (white - black)))


def matrix(rows, start, end):
    t = np.asarray([r[0] for r in rows])
    w = np.asarray([r[2] for r in rows])
    if len(t) == 0 or t[0] > start:
        raise ValueError("gyro coverage")
    points = np.unique(np.r_[start, t[(t > start) & (t < end)], end])
    omega = w[np.searchsorted(t, points[:-1], side="right") - 1]
    result = np.eye(3)
    for m in Rotation.from_rotvec(omega * np.diff(points)[:, None]).as_matrix():
        result = result @ m
    return result


def estimate(pair):
    now, other, mat = pair
    guess = np.empty((H, W, 2), "f4")
    mat = np.ascontiguousarray(mat)
    LIB.rotations(*ptr(mat, guess))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    initial = smooth(other, (guess, None))
    flow = dis.calc(now, initial, None)
    coords = GRID + flow
    return coords + smooth(guess - GRID, (coords, None))


@dataclass
class Entry:
    raw: np.ndarray
    guide: np.ndarray
    gray: np.ndarray
    # Current -> past and past -> current maps, nearest first.
    pairs: list


def compose(previous, forward, backward, limit):
    m0, m1 = quantized(forward), quantized(backward)
    pairs = [(forward, backward, m0, m1)]
    for p, r, _, r1 in previous.pairs[: limit - 1]:
        f = forward + smooth(p - GRID, m0)
        b = r + smooth(backward - GRID, r1)
        pairs.append((f, b, quantized(f), quantized(b)))
    return pairs


def reliability(entry, forward, backward, qf, qb, guide, inv):
    old = smooth(entry.guide, qf)
    diff = np.empty((H, W), "f4")
    LIB.guide_diff(*ptr(guide, old, diff))
    diff = cv2.blur(diff, (5, 5))
    back = smooth(backward - GRID, qf)
    conf = np.empty((H, W), "f4")
    LIB.confidence(*ptr(forward, back, diff, inv, conf))
    return conf


def action(entry, qf, qb, conf, base):
    delta = np.empty((H, W), "f4")
    out = np.empty((H, W, 6), "f4")
    LIB.residual(*ptr(base, entry.raw, *qb, delta))
    LIB.weights(*ptr(delta, *qf, conf, out))
    return out


def rotation_pair(entry, guide, inv, matrix):
    maps = []
    for rot in (matrix, matrix.T):
        coords = np.empty((H, W, 2), "f4")
        rot = np.ascontiguousarray(rot)
        LIB.rotations(*ptr(rot, coords))
        maps.append((coords, quantized(coords)))
    (f, qf), (b, qb) = maps
    old = smooth(entry.guide, qf)
    diff = np.empty((H, W), "f4")
    LIB.guide_diff(*ptr(guide, old, diff))
    diff = cv2.blur(diff, (5, 5))
    conf = np.empty((H, W), "f4")
    LIB.rotation_confidence(*ptr(f, diff, inv, conf))
    return (f, b, qf, qb), conf


class Camera:
    """Single camera stream. push_imu and process are called by one event dispatcher."""

    def __init__(self, max_past=3, workers=4, registration="dis"):
        if registration not in ("dis", "rotation"):
            raise ValueError("unknown registration")
        self.registration = registration
        if max_past not in (0, 1, 2, 3):
            raise ValueError("max_past must be 0..3")
        self.max_past = max_past
        self.pool = ThreadPoolExecutor(workers)
        self.model = torch.jit.load(
            str(CFA / "raw_camera/weights.pt"), map_location="cpu"
        ).eval()
        self.reset()

    def reset(self):
        self.history = History()
        self.imu = deque()
        self.records = deque(maxlen=3)
        self.center = None
        self.frame_id = None
        self.settings = None
        self.rotations = []

    def close(self):
        self.pool.shutdown(wait=True)

    def push_imu(self, stamp, arrival, omega):
        w = np.asarray(omega, "f8")
        if (
            w.shape != (3,)
            or not np.isfinite(w).all()
            or not np.isfinite([stamp, arrival]).all()
            or stamp > arrival + 1e-10
        ):
            raise ValueError("expected finite angular rate and capture <= receipt")
        if self.imu and arrival < self.imu[-1][1]:
            raise ValueError("IMU arrival times must increase")
        self.imu.append((float(stamp), float(arrival), w.copy()))

    def _prepare(self, flow, guide, dose):
        inv = np.empty((H, W), "f4")
        LIB.tolerance(guide.ctypes.data, dose, inv.ctypes.data)
        pairs = compose(self.records[0], *(f.result() for f in flow), self.max_past)
        pre = [
            self.pool.submit(reliability, self.records[i], *pair, guide, inv)
            for i, pair in enumerate(pairs)
        ]
        return pairs, pre

    @torch.inference_mode()
    def process(
        self,
        payload,
        frame_id,
        center,
        light,
        ms,
        publish,
        fmt="u16le",
        black=128,
        white=3968,
    ):
        if (light, ms) not in SETTINGS or not np.isfinite(center):
            raise ValueError("unsupported light, shutter or center")
        if self.center is not None and (
            center <= self.center
            or frame_id <= self.frame_id
            or self.settings != (light, ms)
        ):
            raise ValueError("reset required at stream boundary or setting switch")
        started = time.perf_counter_ns()
        raw = unpack(payload, fmt, black, white)
        if self.center is not None and (
            frame_id != self.frame_id + 1 or center - self.center > 0.05
        ):
            self.history = History()
            self.records.clear()
        direct = to8(mhc(raw))
        guide = to8(mhc(filter_planes(raw, light, ms)))
        gray = cv2.cvtColor(guide, cv2.COLOR_RGB2GRAY)
        prepared = time.perf_counter_ns()
        work = None
        direct_maps = []
        new_rot = []
        eligible = []
        cut = center + ms / 2000
        if self.records and self.max_past:
            eligible = sorted(
                [r for r in self.imu if r[0] <= cut + 1e-12 and r[1] <= cut],
                key=lambda r: r[0],
            )
            if eligible and eligible[0][0] <= self.center:
                rot = matrix(eligible, self.center, center)
                if self.registration == "dis":
                    futures = [
                        self.pool.submit(estimate, pair)
                        for pair in [
                            (gray, self.records[0].gray, rot),
                            (self.records[0].gray, gray, rot.T),
                        ]
                    ]
                    work = self.pool.submit(
                        self._prepare, futures, guide, light * ms / 8
                    )
                else:
                    new_rot = [rot] + [
                        r @ rot
                        for r in self.rotations[
                            : min(len(self.records) - 1, self.max_past - 1)
                        ]
                    ]
                    inv = np.empty((H, W), "f4")
                    LIB.tolerance(guide.ctypes.data, light * ms / 8, inv.ctypes.data)
                    direct_maps = [
                        self.pool.submit(rotation_pair, self.records[i], guide, inv, r)
                        for i, r in enumerate(new_rot)
                    ]
            else:
                self.records.clear()
        # The network and geometry share the filtered planes; registration runs during inference.
        past = self.history.update(guide, light * ms / 8)
        x = (
            torch.from_numpy(np.concatenate((direct, guide, past), axis=-1))
            .permute(2, 0, 1)[None]
            .to(torch.float32, memory_format=torch.channels_last)
        )
        calibration = torch.tensor(
            [[np.log2(light / 200) / 3, (ms - 12) / 8]], dtype=torch.float32
        )
        z = self.model(x, x[:, 6:9], calibration)[0]
        base = (
            z.mul(255)
            .round()
            .clamp(0, 255)
            .byte()
            .permute(1, 2, 0)
            .contiguous()
            .numpy()
        )
        publish(frame_id, "base", base)
        base_sent = time.perf_counter_ns()
        pairs = []
        tasks = []
        if work is not None:
            pairs, pre = work.result()
            for i in reversed(range(len(pairs))):
                tasks.append(
                    self.pool.submit(
                        action, self.records[i], *pairs[i][2:], pre[i].result(), base
                    )
                )
        if direct_maps:
            results = [f.result() for f in direct_maps]
            for i in reversed(range(len(results))):
                p, reliability_field = results[i]
                tasks.append(
                    self.pool.submit(
                        action, self.records[i], *p[2:], reliability_field, base
                    )
                )
        self.rotations = new_rot
        terms = [f.result() for f in tasks]
        n = len(terms)
        alpha, current = SETTINGS[light, ms]
        final = np.empty_like(base)
        pointers = ptr(*terms) + [None] * (3 - n)
        LIB.finish(*ptr(base, raw), *pointers, n, alpha, current, final.ctypes.data)
        publish(frame_id, "candidate", final)
        self.records.appendleft(Entry(raw, guide, gray, pairs))
        self.center = float(center)
        self.frame_id = frame_id
        self.settings = light, ms
        # Retain one sensor record preceding next integration interval. Out-of-order
        # sample stamps are supported by sorting; keep a bounded suffix of arrival time.
        while len(self.imu) > 1 and self.imu[1][1] < center - 1.0:
            self.imu.popleft()
        return dict(
            n_past=n,
            gyro_last_arrival=max((r[1] for r in eligible), default=None),
            cutoff=cut,
            prepare_ms=(prepared - started) * 1e-6,
            base_call_ms=(base_sent - started) * 1e-6,
            candidate_call_ms=(time.perf_counter_ns() - started) * 1e-6,
        )
