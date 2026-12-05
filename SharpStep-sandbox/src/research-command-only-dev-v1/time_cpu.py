"""Time the development arms on CPU and replay one 30 FPS FIFO per arm and clip."""
from collections import deque
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import torch

from run_pilot import (A, B, BOTH, CHECKPOINT, CONDITIONS, CONDITIONS_USED, DATASETS, EVAL, LIB, OUT,
                       RUNS, SPAN, TRAIN, MotionFields, body_pose, command_stream, control_inputs,
                       fit, load_models, load_rollouts, load_stance_clock, maneuver_windows, predict_control,
                       read, with_stance_stream)
from hybrid_restoration import current_guidance
from model import row_batch


def cpu_snapshot():
    return {"load_average": list(os.getloadavg()), "cpu_stat": Path("/proc/stat").read_text().splitlines()[0],
            "pressure": Path("/proc/pressure/cpu").read_text().splitlines()[0]}


def armed_weights(case, wait):
    with np.load(LIB / f"{case}-wait{wait}.npz") as z:
        return tuple(z[f"{BOTH}_{k}"] for k in ("mean", "scale", "intercept", "weights"))


@torch.inference_mode()
def one(image, i, record, control, weights, configs, arm, state, physical, model, rows):
    t0 = perf_counter_ns()
    wait = 0.
    if arm == A:
        pose, mode = None, "guided_image"
    elif arm == B:
        pose = body_pose(control, record["center"][i:i + 1], record["ready"][i:i + 1],
                         record["lever"], weights)[0]
        mode = CHECKPOINT
    else:
        stream, budget, full_weights = configs[arm]
        inputs = control_inputs(record, stream, SPAN, budget, slice(i, i+1), only_mode=BOTH)
        # The logged wait is already a feature. Reuse it instead of timing a duplicate packet lookup.
        wait = float(inputs[0][BOTH][0, (6 + 2) * 7]) * 1000
        pose = predict_control(BOTH, inputs, full_weights)[0]
        mode = CHECKPOINT
    t1 = perf_counter_ns()
    frame = torch.as_tensor(image).permute(2, 0, 1)[None].float().div_(255)
    tensor = None if pose is None else torch.as_tensor(pose, dtype=torch.float32)[None]
    frame, fields = current_guidance(frame, tensor, physical, mode)
    state.appendleft(frame)
    old = list(state) + [state[-1]] * (3 - len(state))
    rgb = torch.cat(old, dim=1).contiguous(memory_format=torch.channels_last)
    t2 = perf_counter_ns()
    restored = model(rgb, fields, rows)
    # Materialize a contiguous 8-bit HWC RGB for the same CPU consumer in every arm.
    pixels = restored.clamp(0, 1).mul(255).round().to(torch.uint8)[0].permute(1, 2, 0).contiguous().numpy()
    t3 = perf_counter_ns()
    return [(t1-t0)/1e6, (t2-t1)/1e6, (t3-t2)/1e6, (t3-t0)/1e6, wait], pixels


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = True
    _, test = [read(d / "manifest.json") for d in DATASETS]
    train = read(DATASETS[0] / "manifest.json")
    train["clips"] = [c for c in train["clips"] if c["split"] == "train"]
    assert {c["seed"] for c in train["clips"]} == {7401,7411,7421}
    assert {c["seed"] for c in test["clips"]} == {7462,7471,7481}
    params = fit(load_rollouts(DATASETS[0], RUNS, train, SPAN))
    records = load_rollouts(EVAL, RUNS, test, SPAN)
    physical = MotionFields(216, 384, .020, .010)
    model = load_models([CHECKPOINT], TRAIN / "models", "cpu")[0][CHECKPOINT]
    rows = row_batch([0], 216, 216, "cpu")
    scale = np.load(LIB / "imu_scale.npy")
    clock = load_stance_clock(LIB)
    batches = []
    order_counts = {}
    host_start = cpu_snapshot()
    for k, clip in enumerate(test["clips"]):
        key = clip["seed"], clip["raw_index"]
        record = with_stance_stream(records[key], clock)
        control = command_stream(record)
        configs = {}
        for case in CONDITIONS_USED:
            stream = CONDITIONS[case].stream(record["time"], record["imu"], scale, np.random.default_rng([741, *key]))
            for budget in (0, 25):
                arm = f"{'C' if budget == 0 else 'D'}_full_{case}_wait{budget}"
                configs[arm] = stream, budget, armed_weights(case, budget)
        arms = [A, B, *configs]
        states = {arm: deque(maxlen=3) for arm in arms}
        times = record["center"]
        windows = maneuver_windows(clip, RUNS, times)
        first = (len(times)//2 if clip["profile"] == "steady" else min(int(w[1][0]) for w in windows))
        assert first >= 8 and first + 32 <= len(times)
        with np.load(EVAL / clip["clip"], allow_pickle=False) as archive:
            frames = archive["combined"]
        times_by_arm = {a: [] for a in arms}
        most_recent_age = []
        for i in range(first - 8, first + 32):
            shift = (i-first+k) % len(arms)
            ordered = arms[shift:] + arms[:shift]
            if ((i-first)//len(arms)+k) % 2:
                ordered.reverse()
            for rank, arm in enumerate(ordered):
                timing, pixels = one(frames[i], i, record, control, params, configs, arm, states[arm],
                                     physical, model, rows)
                if i >= first:
                    order_counts.setdefault(arm, [0] * len(arms))[rank] += 1
                    times_by_arm[arm].append(timing)
                if not pixels.flags.c_contiguous or pixels.shape != (216, 384, 3):
                    raise ValueError("Malformed RGB output")
            if i >= first:
                sample = np.searchsorted(control.delivered_s, record["ready"][i]+1e-10, side="right")-1
                assert sample >= 0 and control.delivered_s[sample] <= record["ready"][i] + 1e-10
                most_recent_age.append(float(1000*(record["ready"][i]-control.measured_s[sample])))
        ready_s = record["ready"][first:first+32]
        assert np.allclose(np.diff(ready_s), 1/30) and np.allclose(ready_s-times[first:first+32], .015)
        for arm, rows_timing in times_by_arm.items():
            finished_ms = 1000*ready_s[0]
            for ready, t in zip(ready_s*1000, rows_timing, strict=True):
                cpu, wait = t[3], t[4]
                started_ms = max(finished_ms, ready+wait)
                finished_ms = started_ms + cpu
                t.extend([started_ms-ready-wait, finished_ms-ready, finished_ms-ready+30])
            if arm in configs:
                stream, budget, _ = configs[arm]
                expected = (stream.wait_for_sample(ready_s, budget)-ready_s)*1000
                np.testing.assert_allclose(expected, np.asarray(rows_timing)[:,4], atol=1e-8)
        batches.append({"seed":key[0], "clip":clip["clip"], "first_frame":first,
                        "age_latest_issued_body_ms_at_ready":most_recent_age, "arms":times_by_arm})
        print(clip["clip"], "timed", flush=True)
    columns = ["motion_estimator", "guidance_stack", "network_rgb_output", "cpu_total", "modeled_packet_wait",
               "modeled_queue_wait", "ready_to_out", "first_row_open_to_out"]
    stats = {}
    for arm in arms:
        data = np.concatenate([b["arms"][arm] for b in batches])
        by_seed = [np.concatenate([b["arms"][arm] for b in batches if b["seed"] == seed]) for seed in (7462,7471,7481)]
        stats[arm] = {"mean_per_seed_p95_ms": dict(zip(columns, np.mean([np.percentile(s,95,axis=0) for s in by_seed],axis=0))),
                      "pooled_median_ms":dict(zip(columns,np.median(data,axis=0))),
                      "deadline_misses_33_33ms_from_ready":int(np.sum(data[:,6]>1000/30))}
        assert len(set(order_counts[arm])) == 1
    host = {"cpu": next(line.split(':')[-1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                         if line.startswith("model name")), "affinity":sorted(os.sched_getaffinity(0)),
            "torch":str(torch.__version__), "cpu_threads":torch.get_num_threads(), "interop_threads":torch.get_num_interop_threads(),
            "platform":platform.platform(), "start":host_start,"finish":cpu_snapshot()}
    result = {"scope":"Warmed FP32 host CPU, modelled arrival plus FIFO, each clip starts with an empty queue. No I/O or camera decode inside CPU timer.",
              "warmup_frames_per_arm_per_clip":8,"timed_frames_per_arm_per_clip":32, "host":host,
              "order_position_counts":order_counts, "columns_ms":columns, "summary":stats, "clips":batches}
    temp = OUT / f".timing.{os.getpid()}.json"
    temp.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    temp.replace(OUT/"timing-cpu.json")
    for arm, row in stats.items(): print(arm, row["mean_per_seed_p95_ms"], flush=True)


if __name__ == "__main__":
    main()
