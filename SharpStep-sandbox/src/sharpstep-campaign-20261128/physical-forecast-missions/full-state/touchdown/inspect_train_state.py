"""Check the four archived contact-state streams against same-clock forces in TRAIN only."""
import json
import numpy as np

from score_state import HERE, FEET, ROOT, read_series


def nearest(clock, query):
    right = np.searchsorted(clock, query).clip(1, len(clock)-1)
    left = right - 1
    return np.where(query-clock[left] <= clock[right]-query, left, right)


def main():
    split = json.loads((HERE.parent.parent / "frozen.json").read_text())
    evidence = {}
    for tag in split["train"]:
        names = [f + k for f in FEET for k in ("_state", "_wrench_force", "_contact")]
        clock, source = read_series(ROOT/tag, "anymal_state_state_estimator", names)
        delta = np.diff(clock)
        skipped = np.r_[0, np.cumsum(delta > 20_000_000)]
        by_foot = {}
        for foot in FEET:
            state = source[foot+"_state"]
            force = np.linalg.norm(source[foot+"_wrench_force"], axis=1)
            assert np.isfinite(force).all()
            edges = np.flatnonzero((state[:-1] == 0) & (state[1:] == 1) & (delta <= 20_000_000)) + 1
            times = clock[edges]
            left = nearest(clock, times - 25_000_000)
            right = nearest(clock, times + 25_000_000)
            ok = ((np.abs(clock[left]-times+25_000_000) <= 3_000_000) &
                  (np.abs(clock[right]-times-25_000_000) <= 3_000_000) &
                  (skipped[right] == skipped[left]))
            available = state < 2
            by_foot[foot] = dict(counts=np.bincount(state, minlength=3).tolist(), valid_step_edges=len(edges),
                                 force_triplets=int(ok.sum()), median_force=[float(np.median(force[i[ok]]))
                                                       for i in (left, edges, right)],
                                 median_force_by_code=[float(np.median(force[state == code]))
                                                        if (state == code).any() else None for code in range(3)],
                                 closed_vs_open_force_correlation=float(np.corrcoef(state[available], force[available])[0,1]),
                                 nominal_contact_codes=np.unique(source[foot+"_contact"]).tolist(),
                                 median_sample_dt_ms=float(np.median(delta)/1e6))
        evidence[tag] = by_foot
    (HERE / "train-state-clock.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

