"""Pure image-only relative rotation from temporally tracked calibrated rays."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SIZE = np.array([480, 320])
LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))


def normalized(u, k, d):
    return cv2.fisheye.undistortPoints(u.astype("f8")[:, None], k, d).reshape(-1, 2)


def unit(uv):
    ray = np.column_stack([uv, np.ones(len(uv))])
    return ray / np.linalg.norm(ray, axis=1, keepdims=True)


def rotation_fit(a, b):
    cov = np.swapaxes(b, -1, -2) @ a
    left, _, right = np.linalg.svd(cov)
    refl = np.linalg.det(left @ right) < 0
    left[..., :, -1] *= np.where(refl, -1, 1)[..., None]
    return left @ right


def enough(mask, image_uv, share):
    if mask.sum() < max(10, share*len(mask)):
        return False
    cells = np.minimum(2, np.floor(3*image_uv[mask]/SIZE).astype(int))
    return len(np.unique(cells, axis=0)) >= 3


def orientation(start, end, k, d):
    n = len(start)
    failure = dict(model="unavailable", pose=None, support=0)
    if n < 12:
        return failure
    a, b = normalized(start, k, d), normalized(end, k, d)
    ra, rb = unit(a), unit(b)
    f = (k[0, 0]+k[1, 1]) / 2
    rng = np.random.default_rng(26901)
    triads = np.array([rng.choice(n, 3, replace=False) for _ in range(48)])
    opts = np.concatenate([rotation_fit(ra, rb)[None], rotation_fit(ra[triads], rb[triads])])
    diff = 1 - np.einsum("mij,nj,ni->mn", opts, ra, rb, optimize=True)
    masks = diff <= 1-np.cos(1.5/f)
    winner = masks[masks.sum(1).argmax()]
    if enough(winner, start, .65):
        rotation = rotation_fit(ra[winner], rb[winner])
        mask = np.einsum("ij,nj,ni->n", rotation, ra, rb) >= np.cos(1.5/f)
        if enough(mask, start, .65):
            return dict(model="rotation", pose=Rotation.from_matrix(rotation).inv().as_rotvec().tolist(),
                        support=int(mask.sum()))
    cv2.setRNGSeed(2902)
    e, mask = cv2.findEssentialMat(a, b, np.eye(3), cv2.RANSAC, .999, 1.5/f)
    if e is None or e.shape != (3,3) or mask is None:
        return failure
    # recoverPose also checks cheirality. The default distant-point truncation
    # limits this branch to visual translation-supported configurations.
    _, rot, _, mask = cv2.recoverPose(e, a, b, np.eye(3), mask=mask)
    mask = mask.ravel().astype(bool)
    if enough(mask, start, .40):
        return dict(model="essential", pose=Rotation.from_matrix(rot).inv().as_rotvec().tolist(),
                    support=int(mask.sum()))
    return failure


def solve(images, k, d):
    mask = np.zeros(images[0].shape, "u1")
    mask[80:240] = 255
    p = cv2.goodFeaturesToTrack(images[0], 600, .01, 5, mask=mask)
    if p is None:
        p = np.empty((0,1,2), "f4")
    start = p[:, 0].copy()
    counts = [len(start)]
    for first, second in zip(images, images[1:]):
        if len(p):
            q, ok, _ = cv2.calcOpticalFlowPyrLK(first, second, p, None, **LK)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(second, first, q, None, **LK)
            valid = ok.ravel().astype(bool) & ok2.ravel().astype(bool)
            valid &= np.linalg.norm(back[:,0]-p[:,0], axis=1) <= 1
            valid &= np.all((q[:,0] >= 3) & (q[:,0] < SIZE-3), axis=1)
            start, p = start[valid], q[valid]
        counts.append(len(start))
    use = (p[:,0,1] >= 80) & (p[:,0,1] < 240)
    solution = orientation(start[use], p[use,0], k, d)
    return dict(counts=counts, central_end=int(use.sum()), **solution)


def synthetic():
    k = np.array([[249.,0,234.],[0,248.,159.],[0,0,1]])
    d = np.array([-.06,.003,-.001,0])
    rng = np.random.default_rng(57)
    xyz = rng.uniform([-2,-.8,3], [2,.8,9], size=(150,3))
    known = Rotation.from_rotvec([.03,.05,-.02])
    def project(x):
        return cv2.fisheye.projectPoints(x[:,None], np.zeros(3), np.zeros(3), k, d)[0][:,0]
    out = {}
    for tag, delta in (("rotation",[0,0,0]),("translation_and_rotation",[.9,.14,.07])):
        estimate = orientation(project(xyz), project(known.inv().apply(xyz - delta)), k, d)
        rot = Rotation.from_rotvec(estimate["pose"])
        error = np.rad2deg((known.inv()*rot).magnitude())
        wrong = np.rad2deg((known*rot).magnitude())
        assert error < .05 and wrong > 5 and estimate["model"] == ("rotation" if tag=="rotation" else "essential")
        out[tag] = dict(estimate=estimate, true_error_deg=float(error), inverse_error_deg=float(wrong))
    return out

