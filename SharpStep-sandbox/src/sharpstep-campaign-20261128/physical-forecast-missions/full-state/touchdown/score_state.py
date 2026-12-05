"""Evaluate frozen GrandTour forecasts stratified by earlier OPEN→CLOSED state estimates."""
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "audit-clock")]
import run_state
from audit import FEET, ROOT, previous, zarr_array

N_BOOT = 20_000
SEED = 391172
GROUPS = ("no_rise_no_update", "rise_no_update", "no_rise_update", "rise_update")


def read_series(folder, stream, names):
    with tarfile.open(folder / (stream + ".tar")) as archive:
        t = zarr_array(archive, stream + "/timestamp")
        ns = np.rint(t.astype(np.longdouble) * 1e9).astype(np.int64)
        assert np.all(np.diff(ns) > 0)
        return ns, {key: zarr_array(archive, stream + "/" + key) for key in names}


def get_cohorts(folder, original, reference):
    frames, _ = read_series(folder, "hdr_front", [])
    gyro, _ = read_series(folder, "stim320_imu", [])
    imu, _ = read_series(folder, "anymal_imu", [])
    command, cmd = read_series(folder, "anymal_command_twist", ["angular"])
    state, legs = read_series(folder, "anymal_state_state_estimator", [f + "_state" for f in FEET])
    cut = frames - 30_500_000
    history = cut[:, None] - np.array([100, 40, 15, 0]) * 1_000_000
    eligible = frames - frames[0] >= 2_000_000_000
    for clock, age, query in ((gyro, 6, history), (command, 200, history),
                              (command, 200, history - 250_000_000), (imu, 20, history),
                              (state, 20, history)):
        _, valid = previous(clock, query, age)
        eligible &= valid.all(axis=1)
    target_grid = frames[:, None] - 5_500_000 + np.arange(12) * 1_000_000
    upper = np.searchsorted(gyro, target_grid)
    eligible &= ((upper > 0) & (upper < len(gyro))).all(1)
    upper = upper.clip(1, len(gyro) - 1)
    eligible &= ((gyro[upper] - gyro[upper - 1]) <= 6_000_000).all(1)
    # This clock-only candidate mask contains the original mask, which also drops
    # nonfinite feature values. Equal lengths prove no such additional row was lost.
    assert eligible.sum() == len(original["y"]) == reference["valid"]
    cut = cut[eligible]
    ic, _ = previous(command, history[eligible], 200)
    changed = np.abs(cmd["angular"][ic[:, 0], 2] - cmd["angular"][ic[:, -1], 2]) >= .10
    np.testing.assert_array_equal(changed, original["event"])
    assert int(changed.sum()) == reference["changed"]
    left, left_ok = previous(state, cut - 40_000_000, 20)
    right, right_ok = previous(state, cut, 20)
    steps = np.diff(state)
    skipped = np.r_[0, np.cumsum(steps > 20_000_000)]
    covered = left_ok & right_ok & (skipped[right] == skipped[left])
    valid_step = steps <= 20_000_000
    any_rise = np.zeros(len(state), dtype=bool)
    foot_report = {}
    for foot in FEET:
        codes = legs[foot + "_state"]
        assert codes.ndim == 1 and len(codes) == len(state) and np.isin(codes, [0, 1, 2]).all()
        before = codes[:-1].astype(np.int64)
        after = codes[1:].astype(np.int64)
        transitions = np.bincount((3 * before + after)[valid_step], minlength=9).reshape(3, 3)
        rising = (before == 0) & (after == 1) & valid_step
        any_rise[1:] |= rising
        foot_report[foot] = dict(values=np.bincount(codes, minlength=3).tolist(),
                                 transitions_valid_step=transitions.tolist(), rises=int(rising.sum()))
    event_time = state[any_rise]
    seen = np.searchsorted(event_time, cut, "right") > np.searchsorted(event_time, cut - 40_000_000, "right")
    report = dict(original=len(cut), covered=int(covered.sum()), rejected_for_state_gap=int((~covered).sum()),
                  rejected_updates=int(((~covered) & changed).sum()), raw_state_rows=len(state),
                  raw_state_median_dt_ms=float(np.median(steps) / 1e6), unsampled_steps=int((~valid_step).sum()),
                  distinct_rising_times=len(event_time), feet=foot_report)
    return (covered, seen, changed), report


def summarize(rows):
    body = np.array([x["body"] for x in rows])
    current = np.array([x["current"] for x in rows])
    index = np.random.default_rng(SEED).integers(len(rows), size=(N_BOOT, len(rows)))
    b = body[index].mean(1)
    c = current[index].mean(1)
    return dict(frames=sum(x["frames"] for x in rows), missions=len(rows), body=float(body.mean()),
                current=float(current.mean()), gain_mrad=float((body - current).mean()),
                gain_pct=float(100 * (1 - current.mean() / body.mean())),
                ci95_mrad=np.quantile(b-c, [.025, .975]).tolist(),
                ci95_pct=np.quantile(100*(1-c/b), [.025, .975]).tolist(),
                positive_missions=int((body > current).sum()))


def contrast(missions, terms):
    differences = []
    for mission in missions.values():
        groups = mission["groups"]
        if all(name in groups for name, _ in terms):
            differences.append(sum(sign*(groups[name]["body"]-groups[name]["current"]) for name, sign in terms))
    d = np.asarray(differences)
    if len(d) < 2:
        return dict(missions=len(d), mean_mrad=float(d.mean()) if len(d) else None, ci95_mrad=None)
    draw = np.random.default_rng(SEED).integers(len(d), size=(N_BOOT, len(d)))
    return dict(missions=len(d), mean_mrad=float(d.mean()), positive_missions=int((d > 0).sum()),
                ci95_mrad=np.quantile(d[draw].mean(1), [.025, .975]).tolist())


def main():
    frozen = json.loads((HERE.parent / "frozen.json").read_text())
    reference = json.loads((HERE.parent / "results.json").read_text())["missions"]
    missions = {}
    for tag in frozen["holdout"]:
        folder = ROOT / tag
        original = run_state.row(folder)
        (covered, seen, changed), report = get_cohorts(folder, original, reference[tag])
        errors = {k: run_state.original.errors(original, k, frozen["models"][k]) for k in ("body", "current")}
        for k, e in errors.items():
            np.testing.assert_allclose(e.mean(), reference[tag]["all"][k], rtol=1e-11)
            np.testing.assert_allclose(e[changed].mean(), reference[tag]["updates"][k], rtol=1e-11)
        groups = {}
        for name, rise, update in zip(GROUPS, [False, True, False, True], [False, False, True, True]):
            selected = covered & (seen == rise) & (changed == update)
            if selected.any():
                groups[name] = dict(frames=int(selected.sum()), **{k: float(e[selected].mean()) for k,e in errors.items()})
        assert sum(v["frames"] for v in groups.values()) == int(covered.sum())
        missions[tag] = dict(coverage=report, groups=groups)
    result = {g: summarize([m["groups"][g] for m in missions.values() if g in m["groups"]]) for g in GROUPS}
    no_update = [("rise_no_update", 1), ("no_rise_no_update", -1)]
    update = [("rise_update", 1), ("no_rise_update", -1)]
    contrasts = dict(no_update=contrast(missions, no_update), update=contrast(missions, update),
                     interaction=contrast(missions, update + [(k, -s) for k,s in no_update]))
    (HERE / "state-results.json").write_text(json.dumps(dict(groups=result, contrasts=contrasts, missions=missions),
                                                       indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

