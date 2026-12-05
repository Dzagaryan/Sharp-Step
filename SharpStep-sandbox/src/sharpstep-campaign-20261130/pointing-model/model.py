"""Pure online observations and features for a timestamped, visible navigation marker."""
from pathlib import Path
import sys
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"target-at-tick"))
from replay import warp


def prepare(spec):
    return {k:[np.asarray(p) for p in a] if k in ("weights", "biases") else np.array(a) for k, a in spec.items()}


def inference(x, model):
    z = np.clip((x-model["off"])/model["scale"], -12., 12.)
    for i, (w, b) in enumerate(zip(model["weights"], model["biases"])):
        z = z@w+b
        if i<len(model["weights"])-1:
            z = np.tanh(z)
    return z[..., 0]


def component(r, g, b, limits):
    lo, rg, gb = limits
    mask = (r>=lo)&(cv2.subtract(r, g)>=rg)&(cv2.subtract(g, b)>=gb)
    mask = cv2.morphologyEx(mask.astype("u1"), cv2.MORPH_CLOSE, np.ones((5, 5), "u1"))
    n, _, sizes, points = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    i = 1+np.argmax(sizes[1:, cv2.CC_STAT_AREA])
    if sizes[i, cv2.CC_STAT_AREA] < 80:
        return None
    return points[i], sizes[i].astype(float)


def observe(rgb):
    r, g, b = cv2.split(rgb)
    base = component(r, g, b, (90, 36, 25))
    if base is None:
        return None
    uv, shape = base
    x, y, w, h, area = shape
    shape_features = [uv[0], uv[1], w, h, area/(w*h), uv[0]-(x+(w-1)/2),
                      uv[1]-(y+(h-1)/2), float(x==0), float(x+w==384),
                      float(y==0), float(y+h==216)]
    for limits in ((75, 28, 18), (110, 44, 30)):
        extra = component(r, g, b, limits)
        use = extra is not None and np.linalg.norm(extra[0]-uv)<25.
        shape_features.extend((extra[0]-uv).tolist() if use else [0., 0.])
        shape_features.append(float(use))
    return uv, np.array(shape_features)


def features(history, t, clock, gyro, kind):
    # history contains (exposure center, observation) for only those valid
    # frames already accepted on a controller tick.
    c, (uv, appearance) = history[-1]
    age = t-c
    times = np.array([s-c for s, _ in history[-5:]])
    centers = np.array([ob[0] for _, ob in history[-5:]])
    old = len(times)>1
    duv = (uv-centers[-2])/(-times[-2]) if old else np.zeros(2)
    visual = uv+duv*age
    extrap = []
    for count, deg in ((3, 1), (5, 1), (3, 2), (5, 2)):
        take = min(count, len(times))
        if take <= deg:
            change = visual-uv
        else:
            # Scaled time keeps the short quadratic fit well conditioned.
            times30 = times[-take:]*30.
            design = np.vander(times30, deg+1)
            coef = np.linalg.lstsq(design, centers[-take:]-uv, rcond=None)[0]
            change = (np.array([(age*30.)**i for i in reversed(range(deg+1))]) @ coef).clip(-40, 40)
        extrap.extend(change)
    x = [*appearance, age*30, float(old), *duv*.0333333333, *(visual-uv),
         *extrap, (uv[0]-191.5)*age, appearance[5]*age, appearance[4]*age]
    analytic = dict(visual=float(visual[0]), fit3=float(uv[0]+extrap[0]), fit5=float(uv[0]+extrap[2]),
                    quadratic3=float(uv[0]+extrap[4]), quadratic5=float(uv[0]+extrap[6]))
    if kind == "visual":
        return np.array(x), analytic
    ts = np.asarray(clock)
    gs = np.asarray(gyro)
    used = ts<=t+1e-10
    ts, gs = ts[used], gs[used]
    if not len(ts):
        return np.r_[x, np.zeros(18)], dict(analytic, gyro_visual=float(visual[0]))
    shift = warp(uv, c, t, ts, gs)-uv
    past_sh = warp(centers[-2], c+times[-2], c, ts, gs)-centers[-2] if old else np.zeros(2)
    remain = (uv-centers[-2]-past_sh)/(-times[-2])*age if old else np.zeros(2)
    gvis = uv+shift+remain
    ic = max(0, np.searchsorted(ts, c, side="right")-1)
    wi, wn = gs[ic], gs[-1]
    x.extend([*shift, *past_sh, *remain, *(gvis-visual), *wi, *wn, *(wn-wi), np.linalg.norm(shift)])
    analytic["gyro_visual"] = float(gvis[0])
    return np.array(x), analytic
