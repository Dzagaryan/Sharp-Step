"""Counterfactual motor opportunities for small early shifts on recorded camera and motor clocks."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
sys.path.insert(0, str(RUNS / "north-star-post-clock-bound-v1"))
from clock_bound import fixed_slots

SETS = {"transfer": "north-star-phase-edge-transfer-v1", "development": "north-star-phase-live-v1"}
OFFSETS = (0, .5, 1, 2, 4, 6, 8)
MODES = ("all", "motor_crossing", "announced_window")
FILES = ("identity.json", "bus.json", "vision/exposure-clock.npz", "wall-clock.npz",
         "actual-actions.npz", "vision/poll-events.json", "vision/camera.json")
inputs = {}


def read(p):
    return json.loads(p.read_text())


def pctl(values, q):
    return round(float(np.percentile(values, q, method="inverted_cdf")), 6)


def load(p):
    inputs[str(p.relative_to(RUNS))] = hashlib.sha256(p.read_bytes()).hexdigest()


def evaluate(folder, family):
    for name in FILES:
        load(folder / name)
    ident = read(folder / "identity.json")
    bus = read(folder / "bus.json")
    issues = [r for r in bus["events"] if r["kind"] == "issued"]
    receipts = [r for r in bus["events"] if r["kind"] == "observer_received"]
    assert len(issues) == 1 and len(receipts) == int(ident["arm"] == "P0")
    packet = issues[0]["packet"]
    camera = read(folder / "vision/camera.json")
    plan = camera["preparations"]
    polls = read(folder / "vision/poll-events.json")["ticks"][:-1]
    enter = np.array([p["enter_wall_s"] for p in polls])
    leave = np.array([p["exit_wall_s"] for p in polls])
    with np.load(folder / "vision/exposure-clock.npz") as z:
        clk = dict(z)
    with np.load(folder / "wall-clock.npz") as z:
        t, host = z["native_time_s"], z["observed_host_monotonic_s"]
    with np.load(folder / "actual-actions.npz") as z:
        tick, ack = z["applied_s"], z["applied_host_monotonic_s"]
        actors = z["raw_actor_12"]
    n = len(clk["frame_id"])
    frames = np.arange(n)
    center = (frames + .5) / 30
    epoch = clk["epoch_host_s"].item()
    assert n == 102 and np.array_equal(clk["frame_id"], frames)
    np.testing.assert_allclose(clk["center_native_s"], center, atol=1e-10, rtol=0)
    np.testing.assert_allclose(tick, [p["native_s"] for p in polls], atol=1e-9, rtol=0)
    np.testing.assert_allclose(t, np.arange(len(t)) / 200, atol=1e-9, rtol=0)
    assert np.min(host - epoch - t) > -1e-7
    measured_slots = np.searchsorted(tick, clk["ack_native_s"] - 1e-9)
    actual = 1000 * (ack[measured_slots] - (epoch + center))
    np.testing.assert_allclose(actual, clk["scheduled_center_to_ack_ms"], atol=1e-6, rtol=0)
    for i, (row, j) in enumerate(zip(camera["frames"], measured_slots)):
        assert row["frame_id"] == i and i in polls[j]["consumed_ids"]
        assert row["ack_actor_sha256"] == hashlib.sha256(actors[j].tobytes()).hexdigest()
        assert row["enhanced_sha"] == row["consumer_rgb_sha256"]
    native_index = lambda arr: np.searchsorted(t, arr - 1e-9)
    motor_index = lambda arr: np.searchsorted(tick, arr - 1e-9)
    initial_sample = native_index(clk["close_native_s"])
    np.testing.assert_allclose(t[initial_sample], clk["capture_complete_native_s"], atol=1e-9, rtol=0)
    initial_floor = motor_index(t[initial_sample])
    assert (np.diff(leave) > 0).all()
    assert np.all(clk["published_host_s"] >= host[initial_sample])
    sensor_slack = 1000 * (clk["open_scheduled_host_s"] - clk["maps_ready_host_s"])
    turn = (center >= packet["apply_sim_s"]) & (center < packet["end_sim_s"]) & (packet["yaw_rad_s"] != 0)
    meta = dict(family=family, route=ident["route"], branch=ident["branch"], arm=ident["arm"], stimulus=ident["stimulus"])
    pre = dict(**meta, recorded_sensor_ready=sum(plan[str(i)]["candidate"]["sensor_ready"] for i in frames),
               slack_actual_open_ms=sensor_slack.tolist(), pre_age_ms=(1000*(clk["maps_ready_host_s"]-epoch-center)).tolist(),
               prep_cpu_ms=(1000*(clk["maps_ready_host_s"]-clk["program_enter_host_s"])).tolist(),
               future_wire_seen=bool(receipts), first_turn_frame=int(frames[turn][0]),
               first_turn_pre_maps_from_issue_host_ms=float(1000*(clk["maps_ready_host_s"][turn][0]-issues[0]["host_monotonic_s"])),
               first_turn_pre_maps_from_receipt_host_ms=float(1000*(clk["maps_ready_host_s"][turn][0]-receipts[0]["host_monotonic_s"])) if receipts else None)
    linear = np.array([f["linear_ready_wall_monotonic_s"] for f in camera["frames"]])
    stages = [host[initial_sample], linear, clk["raw_ready_host_s"], clk["enhanced_ready_host_s"],
              clk["decision_host_s"], clk["published_host_s"]]
    names = ("sample_to_linear", "linear_to_raw", "raw_to_enhanced", "enhanced_to_decision", "decision_to_publish")
    assert all(np.all(right >= left) for left, right in zip(stages, stages[1:]))
    pre["stage_ms"] = {name: (1000 * (right-left)).tolist()
                       for name, left, right in zip(names, stages, stages[1:])}
    pre["stage_ms"]["sample_to_publish"] = (1000 * (stages[-1] - stages[0])).tolist()
    outputs = []
    for mode in MODES:
        for off in OFFSETS:
            shift = off / 1000
            possible_floor = motor_index(t[native_index(clk["close_native_s"] - shift)])
            choose = np.full(n, True) if mode == "all" else (possible_floor < initial_floor if mode == "motor_crossing" else turn.copy())
            # The measured optical preparation must have finished by the earlier planned opening.
            mask = choose & (sensor_slack >= off) if off else choose
            delta = shift * mask
            off_center = center - delta
            off_open = clk["open_native_s"] - delta
            off_close = clk["close_native_s"] - delta
            assert np.all(off_open >= 0) and np.all(off_open[1:] > off_close[:-1])
            samp = native_index(off_close)
            floor = motor_index(t[samp])
            advance = host[initial_sample] - host[samp]
            before = fixed_slots(clk["publish_host_s"]-advance, t[samp], tick, enter, leave)
            after = fixed_slots(clk["published_host_s"]-advance, t[samp], tick, enter, leave)
            assert np.all(after >= 0) and np.all(before >= floor) and np.all(before <= after)
            if off == 0:
                assert np.all(before == measured_slots) and np.all(after == measured_slots)
            assert np.all(after <= measured_slots) and np.all(np.diff(after) >= 0)
            stamp = clk["published_host_s"] - advance
            grace_end = np.maximum(leave, enter + .003)
            optimistic = fixed_slots(stamp, t[samp], tick, enter, grace_end)
            assert np.all(optimistic >= floor) and np.all(optimistic <= after)
            all_ack = np.maximum(ack[optimistic], stamp + (ack - leave)[optimistic])
            actual_ack = ack[measured_slots]
            accept = (optimistic < measured_slots) & (all_ack < actual_ack)
            opt_ack = np.where(accept, all_ack, actual_ack)
            opt_slots = np.where(accept, optimistic, measured_slots)
            prior = after < measured_slots
            budget_curves = {}
            if mode == "all":
                for limit in (0,2,4,6,8,10,12):
                    capped = np.minimum(stamp, host[samp]+limit/1000.)
                    slots = fixed_slots(capped, t[samp], tick, enter, leave)
                    assert np.all((slots >=floor) & (slots <= after))
                    budget_curves[str(limit)] = (1000*(ack[slots]-(epoch+center))).tolist()
            outputs.append(dict(**meta, budget_curves=budget_curves, mode=mode, advance_ms=off, moved_count=int(mask.sum()) if off else 0,
                         pre_misses=int((choose & ~mask).sum()) if off else 0, min_interval_ms=float(np.diff(off_center).min()*1000),
                         achieved_slot_change=int(prior.sum()), actual_n=n, turn_n=int(turn.sum()), first_stop=next((i for i,row in enumerate(camera["frames"]) if row["first_stop_action"]),None),
                         optimistic_age_ms=(1000*(opt_ack-(epoch+center))).tolist(),
                         optimistic_earlier=int((opt_slots<measured_slots).sum()),
                         optimistic_concurrent=int(np.sum(np.diff(opt_slots) == 0)),
                         earlier=int(np.sum(after<measured_slots)), ambiguous=int(np.sum(before!=after)),
                         same_slot_neighbours=int((np.diff(after)==0).sum()), floor_ms=np.round(1000*(tick[floor]-center),6).tolist(),
                         age_ms=(1000*(ack[after]-(epoch+center))).tolist(), turn=turn.tolist(), advanced_mask=(delta>0).tolist(),
                         slot_delta=(measured_slots-after).tolist()))
    return pre, outputs


def aggregate(data):
    def join(key):
        return np.concatenate([np.array(r[key]) for r in data])
    age, mask = join("age_ms"), join("turn").astype(bool)
    return dict(n=int(len(age)), advance=data[0]["advance_ms"], routes=len(data), p95=pctl(age,95),
                capped_stage_p95={k:pctl(np.concatenate([r["budget_curves"][k] for r in data]),95)
                                  for k in data[0]["budget_curves"]},
                turn_p95=pctl(age[mask],95), optimistic_p95=pctl(join("optimistic_age_ms"),95),
                optimistic_earlier=sum(x["optimistic_earlier"] for x in data),
                optimistic_concurrent=sum(x["optimistic_concurrent"] for x in data), schedule_floor_p95=pctl(join("floor_ms"),95),
                turn_floor_p95=pctl(join("floor_ms")[mask],95), shifts=sum(r["moved_count"] for r in data),
                pre_misses=sum(r["pre_misses"] for r in data), earlier=sum(r["earlier"] for r in data),
                ambiguous=sum(r["ambiguous"] for r in data), concurrent=sum(r["same_slot_neighbours"] for r in data),
                turn_earlier=int(np.sum(join("slot_delta")[mask]>0)),
                first_stop_proxy_earlier=sum(r["first_stop"] is not None and r["slot_delta"][r["first_stop"]]>0 for r in data),
                min_interval_ms=round(min(r["min_interval_ms"] for r in data),4),
                by_route_gain={r["route"]:pctl(r["age_ms"],95) for r in data})


def main():
    predata = []
    cases = []
    for family, subdir in SETS.items():
        arms = ("S0",) if family == "transfer" else ("S0","P0")
        candidates = sorted((RUNS / subdir / "cases").iterdir())
        for p in candidates:
            if p.name.split("-")[-2] not in arms:
                continue
            pre, outcomes = evaluate(p, family)
            predata.append(pre)
            cases.extend(outcomes)
    assert len(predata) == 40 and len(cases) == len(predata)*len(OFFSETS)*len(MODES)
    names = sorted({(r["family"],r["arm"],r["stimulus"],r["mode"]) for r in cases})
    result = {}
    for group in names:
        group_rows=[r for r in cases if (r["family"],r["arm"],r["stimulus"],r["mode"]) == group]
        sub=[aggregate([r for r in group_rows if r["advance_ms"]==x]) for x in OFFSETS]
        for a in sub:
            a["gain_ms"]=round(sub[0]["p95"]-a["p95"],6)
            a["turn_gain_ms"]=round(sub[0]["turn_p95"]-a["turn_p95"],6)
            a["by_route_p95_ms"]=a.pop("by_route_gain")
            a["routes_with_gain_at_least_5_ms"]=sum(sub[0]["by_route_p95_ms"][k]-v >= 5 for k,v in a["by_route_p95_ms"].items())
        result["/".join(group)] = sub
    (HERE/"results.json").write_text(json.dumps(dict(groups=result,pre=predata),indent=1,allow_nan=False)+"\n")
    with (HERE/"routes.csv").open("w") as f:
        writer=csv.writer(f)
        writer.writerow("family arm stimulus route mode advance_ms n changes displaced_native_slots pre_misses overlaps p95_ms floor_p95_ms turn_p95_ms".split())
        for r in cases:
            writer.writerow([r[k] for k in ("family","arm","stimulus","route","mode","advance_ms","actual_n","moved_count","earlier","pre_misses","same_slot_neighbours")]+[pctl(r["age_ms"],95),pctl(r["floor_ms"],95),pctl(np.array(r["age_ms"])[r["turn"]],95)])
    (HERE/"inputs.sha256").write_text("".join(f"{v}  ../{k}\n" for k,v in sorted(inputs.items())))


if __name__ == "__main__":
    main()
