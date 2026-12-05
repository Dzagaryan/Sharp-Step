"""Conditional phase coverage for the observed event and native motor deadline."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIVE = HERE.parents[1] / "north-star-light-switch-live-v1"


def read(name):
    return json.loads((LIVE / name).read_text())


def main():
    design = read("design.json")
    doses = read("doses.json")
    routes = read("results.json")["routes"]
    grid = 20000
    out = []
    for clip in design["clips"]:
        state = clip["clip_id"]
        event = clip["signal_s"]
        eligible = [row["tick"] for row in doses[state]
                    if row["tick"] is not None and row["additional_cm"] <= 100 * design["tolerance_m"]]
        first_unsafe = min(row["tick"] for row in doses[state]
                           if row["tick"] is not None and row["additional_cm"] > 100 * design["tolerance_m"])
        prefix = first_unsafe - 1
        assert prefix in eligible
        for arm in ("F8", "F20"):
            case, = (LIVE/"cases").glob(f"{state}-*-{arm}-stop")
            assert prefix == routes[f"{state}/stop/{arm}"]["last_safe"]
            with np.load(case/"vision/exposure-clock.npz") as clock:
                sub = clock["subframe_native_s"]
                closes = clock["close_native_s"]
                lag_by_frame = (closes[:, None] - sub) * 1000
                np.testing.assert_allclose(lag_by_frame, np.broadcast_to(lag_by_frame[0], lag_by_frame.shape), atol=1e-9)
                np.testing.assert_allclose(np.diff(closes), 1/30, atol=1e-10)
                for definition, last_tick in (("safe_prefix", prefix), ("last_observed_safe_tick", max(eligible))):
                    available = 1000 * (last_tick / design["control_hz"] - event)
                    for hz in ((15,30,60) if arm=="F8" else (15,30)):
                        period = 1000/hz
                        possible_closes = (np.arange(grid) + .5) * period / grid
                        for count in (1,12):
                            latest_offset = float(lag_by_frame[0,-count])
                            require_additional_period = (possible_closes < latest_offset)
                            first_usable = possible_closes + period * require_additional_period
                            for service in (0,2.5,5):
                                continuous_upper = min(1, max(0, (available - service)/period))
                                closed_form = min(1, max(0, (available - service - latest_offset)/period))
                                numeric = np.mean(first_usable + service <= available)
                                assert abs(numeric-closed_form) <= 1.01/grid
                                native_relevant = ((sub >= event).sum(axis=1) >= count)
                                actual_i = int(np.flatnonzero(native_relevant)[0])
                                actual = float(1000*(closes[actual_i]-event) + service)
                                if hz==30:
                                    first = 1000 * (closes[closes >= event][0]-event)
                                    estimate = first + service + (period if first < latest_offset-1e-9 else 0)
                                    assert abs(estimate-actual)<1e-8
                                out.append(dict(state=state,arm=arm,hz=hz,samples_needed=count,service_ms=service,
                                                dose_rule=definition,deadline_tick=last_tick,event_to_last_safe_ms=available,
                                                threshold_offset_from_close_ms=latest_offset,ideal_continuous_limit=continuous_upper,
                                                exact_phase_fraction_bound=closed_form,phase_grid_fraction=numeric,
                                                native_first_frame=actual_i if hz==30 else None,
                                                native_phase_earliest_ready_ms=actual if hz==30 else None))
    with (HERE/"phase-coverage.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=out[0]); w.writeheader(); w.writerows(out)
    return out


if __name__ == "__main__":
    print(len(main()), "conditional phase cells")
