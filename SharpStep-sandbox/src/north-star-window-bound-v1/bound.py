"""Post-hoc ceiling for a finite family of exposure sequences."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack, csr_matrix

ROOT = Path(__file__).resolve().parent
RENDER = ROOT.parent / "north-star-window-optics-v1"
NATIVE = ROOT.parent / "north-star-preview-confirm-v1"
sys.path.insert(0, str(ROOT.parents[1] / "restoration"))
from evaluate_feature_tracks import grayscale, reference_tracks, follow_tracks

cv2.setNumThreads(1)
N = 12
FIDS = np.arange(36, 48)
BRANCHES = ("positive", "negative", "hold")
CASES = [f"confirm-{seed:02}-{branch}" for seed in range(1, 13) for branch in BRANCHES]
BASES = ("raw2", "raw8", "photon2", "photon8")
COLS = ("epe_px192", "retention", "full_db", "crop_db")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False,
            default=lambda q: q.item() if isinstance(q, np.generic) else q.tolist(),
        )
        + "\n"
    )


def masks():
    family = {
        "".join(str(int(i >= k) ^ flip) for i in range(N))
        for flip in (0, 1)
        for k in range(N + 1)
    }
    assert len(family) == 24
    for period in (1, 2, 3):
        for flip in (0, 1):
            family.add("".join(str((i // period) % 2 ^ flip) for i in range(N)))
    assert len(family) == 30
    return sorted(family)


def clock(native, centers):
    with np.load(native / "physics/trajectory.npz") as a:
        ticks = a["time_s"]
    with np.load(native / "vision/all-actor-applications.npz") as a:
        slots = a["applied_sim_s"]
    assert np.allclose(np.diff(ticks), 0.005) and np.allclose(np.diff(slots), 0.02)
    closure = centers + np.array([[0.001], [0.004]])
    received = ticks[np.searchsorted(ticks, closure - 1e-10)]
    first = slots[np.searchsorted(slots, received - 1e-10)]
    return dict(
        center_s=centers.tolist(),
        closure_s=closure.tolist(),
        sample_s=received.tolist(),
        first_slot_s=first.tolist(),
        age_ms=(1000 * (first - centers)).tolist(),
    )


def scores(seq, truth, eligible, psn, mask):
    idx = np.array([int(x) for x in mask])
    photom = psn[idx, np.arange(N)].mean(axis=0).tolist()
    if not np.any(eligible):
        return [None, None, *photom]
    frames = [seq[ix][i] for i, ix in enumerate(idx)]
    live, errs = follow_tracks(frames, truth, 2.0)
    final = np.clip(np.nan_to_num(errs[-1, eligible] / 2.0, nan=2.0), 0, 2)
    return [
        float(final.mean(dtype=np.float64)),
        float(live[-1, eligible].mean()),
        *photom,
    ]


def batch_all(seq, truth, eligible, psn):
    """Share LK prefixes; batch all points from prefixes with the same image pair."""
    ids = np.flatnonzero(eligible)
    n = len(ids)
    expected = truth[:, ids]
    points = np.repeat(expected[0:1], 2, axis=0).copy()
    flow = np.ones((2, n), bool)
    ret = flow.copy()
    criteria = dict(
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.002),
    )
    for i in range(1, N):
        count = len(points) * 2
        xy = np.zeros((count, n, 2), "f4")
        ok = np.zeros((count, n), bool)
        live = ok.copy()
        for p in range(2):
            src = np.arange(p, len(points), 2)
            initial = np.ascontiguousarray(points[src].reshape(-1, 1, 2))
            for cur in range(2):
                target = 2 * src + cur
                for ix in range(0, len(src), 128):
                    subset = slice(ix, min(ix + 128, len(src)))
                    selected = src[subset]
                    dest = target[subset]
                    original = initial[ix * n : (ix + len(selected)) * n]
                    tracked, fwd, _ = cv2.calcOpticalFlowPyrLK(
                        seq[p][i - 1], seq[cur][i], original, None, **criteria
                    )
                    back, bwd, _ = cv2.calcOpticalFlowPyrLK(
                        seq[cur][i], seq[p][i - 1], tracked, None, **criteria
                    )
                    coords = tracked.reshape(-1, n, 2)
                    fb = np.linalg.norm(back - original, axis=2).reshape(-1, n)
                    successful = (
                        flow[selected]
                        & fwd.reshape(-1, n).astype(bool)
                        & bwd.reshape(-1, n).astype(bool)
                        & (fb <= 2.0)
                    )
                    xy[dest] = np.where(successful[:, :, None], coords, 0.0)
                    ok[dest] = successful
                    live[dest] = (
                        ret[selected]
                        & successful
                        & (np.linalg.norm(coords - expected[i], axis=2) <= 1.5)
                    )
        points, flow, ret = xy, ok, live
    error = np.where(
        flow, np.clip(np.linalg.norm(points - expected[-1], axis=2) / 2, 0, 2), 2.0
    )
    bits = (np.arange(4096)[:, None] >> np.arange(11, -1, -1)) & 1
    return np.column_stack(
        [
            error.mean(axis=1, dtype=np.float64),
            ret.mean(axis=1),
            psn[bits, np.arange(N)].mean(axis=1),
        ]
    )


def evaluate(case, exhaustive=False):
    source = RENDER / "cases" / (case + ".npz")
    with np.load(source, allow_pickle=False) as f:
        assert np.array_equal(f["frame_id"], np.arange(30, 48))
        idx = np.arange(6, 18)
        centers = f["center_s"][idx]
        np.testing.assert_allclose(centers, (FIDS + 0.5) / 30, atol=1e-9, rtol=0)
        gt = f["sharp"][idx]
        gs = grayscale(gt)
        truth, detected, _ = reference_tracks(
            gs[0],
            f["depth"][idx],
            f["position"][idx],
            f["rotation"][idx],
            max_depth=1.0,
        )
        eligible = (
            follow_tracks(gs, truth, 2.0)[0][-1]
            if truth.shape[1]
            else np.empty(0, bool)
        )
        reference = {}
        outputs = {}
        exhaustive_values = None
        for prefix in ("raw", "photon"):
            frames = [f[prefix + str(ms)][idx] for ms in (2, 8)]
            seq = [grayscale(x) for x in frames]
            psn = []
            for fr in frames:
                err = (fr.astype("f4") - gt) ** 2
                psn.append(
                    np.stack(
                        [
                            10 * np.log10(255**2 / z.mean(axis=(1, 2, 3), dtype="f8"))
                            for z in (err, err[:, 8:-8, 8:-8])
                        ],
                        axis=1,
                    )
                )
            psn = np.asarray(psn)
            if prefix == "raw":
                for val, ms in ((0, 2), (1, 8)):
                    reference[prefix + str(ms)] = scores(
                        seq, truth, eligible, psn, str(val) * N
                    )
                continue
            best = "".join(str(int(b >= a)) for a, b in zip(psn[0, :, 0], psn[1, :, 0]))
            for mask in sorted(set(masks() + [best])):
                outputs[mask] = scores(seq, truth, eligible, psn, mask)
            for val, ms in ((0, 2), (1, 8)):
                reference["photon" + str(ms)] = outputs[str(val) * N]
            if exhaustive and np.any(eligible):
                exhaustive_values = batch_all(seq, truth, eligible, psn)
                for mask, expected in outputs.items():
                    got = exhaustive_values[int(mask, 2)]
                    np.testing.assert_allclose(got, expected, atol=1e-5, rtol=0)
                    assert got[1] == expected[1]
    out = ROOT / "scores"
    out.mkdir(exist_ok=True)
    report = dict(
        case=case,
        input_sha256=sha(source),
        detected=int(detected),
        visible=truth.shape[1],
        eligible=int(eligible.sum()),
        oracle_psnr_mask=best,
        reference=reference,
        finite=outputs,
        clock=clock(NATIVE / "cases" / case, centers),
    )
    write_json(out / (case + ".json"), report)
    if exhaustive_values is not None:
        np.savez_compressed(
            out / (case + "-4096.npz"),
            metrics=exhaustive_values,
            mask_id=np.arange(4096),
            columns=np.array(COLS),
        )


def optimize(arr, targets):
    """Exactly one full path per branch; compare to specified cohort-average guards."""
    lens = [len(x) for x in arr]
    n = len(lens)
    flat = np.concatenate(arr)
    row_id = np.repeat(np.arange(n), lens)
    one = coo_matrix(
        (np.ones(len(flat)), (row_id, np.arange(len(flat)))), shape=(n, len(flat))
    ).tocsr()
    no_guard = np.array([q[:, 0].argmin() for q in arr])

    def selected(indices):
        vals = np.stack([q[j] for q, j in zip(arr, indices)])
        return dict(
            metrics=vals.mean(axis=0).tolist(), indices=[int(j) for j in indices]
        )

    un = selected(no_guard)
    out = dict(unguarded=un, guarded={})
    for key, reference in targets.items():
        minimum = np.asarray(reference[1:]) - np.array([0.03, 0.1, 0.1])
        if np.all(np.asarray(un["metrics"][1:]) >= minimum - 1e-10):
            out["guarded"][key] = dict(**un, certified_gap=0.0)
            continue
        constraint = LinearConstraint(
            vstack([one, csr_matrix(flat[:, 1:].T / n)]),
            np.r_[np.ones(n), minimum],
            np.r_[np.ones(n), [np.inf] * 3],
        )
        sol = milp(
            flat[:, 0] / n,
            integrality=np.ones(len(flat)),
            bounds=Bounds(0, 1),
            constraints=constraint,
            options={"mip_rel_gap": 1e-9},
        )
        if sol.status == 2:
            out["guarded"][key] = dict(feasible=False)
            continue
        if not sol.success:
            raise ValueError(sol.message)
        indices = [int(np.argmax(x)) for x in np.split(sol.x, np.cumsum(lens)[:-1])]
        best = selected(indices)
        assert sol.mip_gap < 1e-7 and np.all(
            np.asarray(best["metrics"][1:]) >= minimum - 1e-6
        )
        out["guarded"][key] = dict(**best, certified_gap=sol.mip_gap)
    return out


def analyze_group(rows, all_masks=False):
    folds = [r["case"] for r in rows]
    all_keys = []
    choices = []
    for r in rows:
        if all_masks:
            with np.load(ROOT / "scores" / (r["case"] + "-4096.npz")) as f:
                choices.append(f["metrics"])
                all_keys.append([format(i, "012b") for i in f["mask_id"]])
        else:
            all_keys.append(sorted(r["finite"]))
            choices.append(np.array([r["finite"][s] for s in all_keys[-1]]))
    baselines = {
        k: np.array([r["reference"][k] for r in rows]).mean(axis=0) for k in BASES
    }
    b = np.array(list(baselines.values()))
    targets = {**baselines, "all_four": np.r_[b[:, 0].min(), b[:, 1:].max(axis=0)]}
    optimum = optimize(choices, targets)

    def describe(sol):
        if "indices" not in sol:
            return sol
        mask = [a[j] for a, j in zip(all_keys, sol.pop("indices"))]
        ages = []
        improved_against = {ms: 0 for ms in ("2", "8")}
        for r, m in zip(rows, mask, strict=True):
            i = np.array(list(m), int)
            a = np.array(r["clock"]["age_ms"])
            observed = a[i, np.arange(N)]
            ages.extend(observed)
            for base, key in enumerate(("2", "8")):
                improved_against[key] += int((observed < a[base] - 1e-7).sum())
        return dict(
            **sol,
            mask_by_case=dict(zip(folds, mask)),
            optimistic_closure_clock=dict(
                centers=len(ages),
                mean_age_ms=float(np.mean(ages)),
                p95_age_ms=float(np.quantile(ages, 0.95, method="inverted_cdf")),
                earlier_real_slots_vs_fixed=improved_against,
            ),
        )

    optimum["unguarded"] = describe(optimum["unguarded"])
    for key, val in list(optimum["guarded"].items()):
        opt = describe(val)
        if "metrics" in opt:
            opt["epe_gain"] = float(targets[key][0] - opt["metrics"][0])
        optimum["guarded"][key] = opt
    shared = {}
    for mask in masks() + ["per_frame_full_psnr"]:
        vals = [
            r["finite"][
                r["oracle_psnr_mask"] if mask == "per_frame_full_psnr" else mask
            ]
            for r in rows
        ]
        shared[mask] = np.mean(vals, axis=0).tolist()
    return dict(
        cases=folds,
        complete_seeds=len(rows) // 3,
        references={k: v.tolist() for k, v in baselines.items()},
        simultaneous_reference=targets["all_four"].tolist(),
        cohort_common_schedules=shared,
        common_lowest_epe_method=min(shared, key=lambda k: shared[k][0]),
        oracle=optimum,
    )


def summarize():
    rows = [
        json.loads((ROOT / "scores" / (case + ".json")).read_text()) for case in CASES
    ]
    positive = [r for r in rows if r["eligible"]]
    complete = [
        r
        for i in range(0, len(rows), 3)
        if all(q["eligible"] for q in rows[i : i + 3])
        for r in rows[i : i + 3]
    ]
    out = dict(
        columns=COLS,
        mask_definition="0=GS2, 1=GS8; first digit=frame36",
        independent_seeds=12,
        assigned_windows=len(rows),
        defined_windows=len(positive),
        eligible=sum(r["eligible"] for r in rows),
        cases_without_support=[r["case"] for r in rows if not r["eligible"]],
        all_windows_identified=len(complete) == 36,
        counts={r["case"]: r["eligible"] for r in rows},
        all_condition=[r["case"] for r in complete],
        finite=analyze_group(complete) if complete else None,
    )
    first = rows[:3]
    if all(
        r["eligible"] and (ROOT / "scores" / (r["case"] + "-4096.npz")).exists()
        for r in first
    ):
        out["first_route_finite"] = analyze_group(first)
        out["first_route_exhaustive"] = analyze_group(first, True)
    write_json(ROOT / "results.json", out)
    with (ROOT / "all-schedules.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "case",
                "schedule",
                "source",
                "eligible",
                *COLS,
                "mean_optimistic_center_to_slot_ms",
                "p95_optimistic_center_to_slot_ms",
            ]
        )
        for r in rows:
            for name, metric in [*r["finite"].items(), *r["reference"].items()]:
                m = (
                    name
                    if set(name) <= {"0", "1"}
                    else ("1" if name.endswith("8") else "0") * N
                )
                arr = np.array(r["clock"]["age_ms"])[
                    np.array(list(m), int), np.arange(N)
                ]
                w.writerow(
                    [
                        r["case"],
                        m,
                        name if name in BASES else "photon_variable",
                        r["eligible"],
                        *metric,
                        np.mean(arr),
                        np.quantile(arr, 0.95, method="inverted_cdf"),
                    ]
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["case", "exhaustive", "summary"])
    ap.add_argument("case", nargs="?", choices=CASES)
    args = ap.parse_args()
    if args.action == "summary":
        summarize()
    else:
        evaluate(args.case, args.action == "exhaustive")
