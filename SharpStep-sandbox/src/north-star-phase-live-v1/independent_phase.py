"""Native camera/motor timing, independent RGB integration, and physical matched trials."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "north-star-edge-confirm-v1"
sys.path.insert(0, str(OLD))
import verify_edge as v
from mixture import MixtureDetector
from heads import LiveHead
from servo_motion import ServoMotion
from photon_restore import filter_rgb
from render import FX, CX, CY

a = v.a
D = a.read(ROOT / "design.json")
nom = (np.arange(102) + 0.5) / 30
FRACTION = (np.arange(24) + 0.5) / 24 - 0.5
near = a.near


def restore(head, raw, pose, ms):
    clean = filter_rgb(raw, 1000, ms)
    if not np.any(pose):
        return clean
    samples = []
    for end in head.endpoints(pose, ms):
        rotation = Rotation.from_rotvec(end[3:]).as_matrix().astype("f4")
        cloud = cv2.transform(head.decoder.points - end[:3].astype("f4"), rotation.T)
        scale = -FX / np.maximum(cloud[:, :, 0], 0.1)
        x = (CX + cloud[:, :, 1] * scale).astype("f4")
        y = (CY + cloud[:, :, 2] * scale).astype("f4")
        u, v = cv2.convertMaps(x, y, cv2.CV_16SC2)
        samples.append(
            cv2.remap(clean, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        )
    avg = cv2.addWeighted(samples[0], 0.5, samples[1], 0.5, 0)
    gain = float(head.decoder.weights[-1])
    return cv2.addWeighted(clean, 1 + gain, avg, -gain, 0)


def verify_program(state, cam, images, centers, seen, t, host):
    ingest = state["ingress"]
    assert ingest["arm"] == "S" and set(ingest["signals"]) == {"imu", "joint", "stance"}
    for k, f, step, delay in [
        ("imu", "imu", 20, 0.020),
        ("joint", "joints", 4, 0.020),
        ("stance", "contacts_n", 2, 0.005),
    ]:
        z = ingest["signals"][k]
        near(z["t"], t[::step])
        near(z["arrived"], t[::step] + delay)
        assert z["sha256"] == a.sha(state[f][::step].astype("f4"))
    raw, done = images
    outputs = []
    k = 0
    with tempfile.TemporaryDirectory() as d:
        head = LiveHead(
            d,
            cam["seed"],
            "sensor",
            102,
            capture="motion_s",
            restoration="photon_s",
            light=1000,
            subframes=24,
            trace_only=True,
        )
        sensor = ServoMotion()
        sensor.channels = head.motion.channels
        for i, c in enumerate(centers):
            row = cam["frames"][i]
            prep = cam["preparations"][str(i)]
            metadata = prep["candidate"]
            lock = np.floor((c - 0.020) * 200 + 1e-8) / 200
            due = max(t[0], lock)
            while k < len(t) and t[k] <= due + 1e-9:
                imu, joints, force = [
                    state[q][k] for q in ("imu", "joints", "contacts_n")
                ]
                head.telemetry(t[k], imu[:3], imu[3:], joints[:12], joints[12:], force)
                k += 1
            near(lock, metadata["cutoff_s"])
            near(lock, prep["native_lock_s"])
            near(due, prep["native_called_s"])
            pose = sensor.predict(c, lock, "S_joint")
            score = a.proxy(pose)
            near(score, metadata["score_px"], 1e-7)
            short = bool(sensor.last_valid and score >= a.NOM)
            arrived = bool(seen and seen["sim_s"] <= lock + 1e-10)
            active = bool(
                arrived
                and seen["packet"]["yaw_rad_s"] != 0
                and seen["packet"]["apply_sim_s"] <= c < seen["packet"]["end_sim_s"]
            )
            assert (
                metadata["sensor_short"] == short
                and metadata["plan_active"] == active
                and metadata["receipt_seen"] == arrived
            )
            if arrived:
                assert seen["host_monotonic_s"] <= prep["host_prepare_s"]
            requested = 2 if short or active else 8
            assert requested == metadata["ms"] and metadata["plan_override"] == (
                active and not short
            )
            ms = row["exposure_ms"]
            if ms != requested:
                assert prep["selection"] == "missed-programming-fallback" and ms == 8
            assert ms == prep["ms"] and prep["host_maps_ready_s"] <= np.interp(
                row["open_s"], t, host
            )
            restored = restore(
                head, raw[i], head.motion.predict(c, lock, "S_joint"), ms
            )
            assert np.array_equal(restored, done[i]), ("wrong postprocessing", i)
            outputs.append((ms, bool(active and not short)))
    return outputs


def probe(world, seed, i, ms, c, interp, rot, kind, event, row, raw):
    times = c + FRACTION * ms / 1000
    xyz = interp(times)
    R = rot(times).as_matrix()
    linear, reds, area = world.acquire(times, xyz, R)
    mask = np.array(reds)
    aarea = np.array(area)
    assert np.array_equal(mask, (times >= event) & (kind == "stop"))
    assert a.sha(a.to_uint8(linear)) == row["clean_sha"] and a.sha(
        a.independent_noise(linear, seed, i, ms)
    ) == row["raw_sha"] == a.sha(raw)
    return dict(
        frame=i,
        center_native_s=c,
        open_s=row["open_s"],
        close_s=row["close_s"],
        ms=ms,
        subframe_s=times.tolist(),
        red=reds,
        visible_area=area,
        red_samples=int(mask.sum()),
        red_visible_samples=int(np.count_nonzero(mask & (aarea > 0))),
        red_area_min=int(aarea[mask].min()) if mask.any() else None,
        red_area_max=int(aarea[mask].max()) if mask.any() else None,
        red_area_integral=float(np.mean(aarea * mask)),
        min_any_area=int(aarea.min()),
        max_any_area=int(aarea.max()),
    )


def live(spec, branch, arm, kind):
    phase = D["camera_phase_s"][arm]
    centers = nom + phase
    event = spec["signal_s"]
    folder = ROOT / "cases" / "-".join((spec["clip_id"], branch, arm, kind))
    vis = folder / "vision"
    state = v.physical_state(folder)
    cam = a.read(vis / "camera.json")
    ctrl = a.read(folder / "controller.json")
    rows = cam["frames"]
    state["rows"] = rows
    ident = a.read(folder / "identity.json")
    bus = a.read(folder / "bus.json")
    whether = arm[0] == "P"
    for recording in (cam, ctrl, ident):
        assert (
            recording["camera_phase_s"] == phase
            and recording["preview_available"] == whether
            and recording["arm"] == arm
        )
    assert (
        cam["post_modalities"] == cam["optical_arm"] == "S"
        and cam["material"] == kind
        and cam["seed"] == spec["scene_seed"]
    )
    seen = a.channel(bus, "C" if whether else "S", branch)
    state["ingress"] = a.read(vis / "optical-ingress.json")
    # All camera and motor comparisons use the actual pose stream and immutable observation.
    t = state["t"]
    q = state["cq"]
    p = state["cp"]
    near(state["cq"], state["q"], 2e-6)
    near(
        p,
        state["root"]
        + Rotation.from_quat(state["q"][:, [1, 2, 3, 0]]).apply(D["camera_offset_m"]),
        2e-6,
    )
    rot = Slerp(t, Rotation.from_quat(q[:, [1, 2, 3, 0]]))
    interp = lambda times: np.stack([np.interp(times, t, v) for v in p.T], axis=1)
    with (
        np.load(vis / "camera.npz") as frame,
        np.load(vis / "motor-rgb.npz") as motor,
        np.load(vis / "exposure-clock.npz") as ck,
        np.load(folder / "wall-clock.npz") as wn,
        np.load(vis / "centers.npz") as cf,
    ):
        raw = frame["raw_rgb"]
        enh = frame["enhanced_rgb"]
        ids = motor["frame_id"]
        assert raw.shape == enh.shape == (102, 216, 384, 3) and len(rows) == 102
        assert np.array_equal(enh[ids], motor["enhanced_rgb"]) and list(ids) == [
            i for i, r in enumerate(rows) if r["ack_wall_s"] is not None
        ]
        near(cf["position_m"], interp(centers), 2e-7)
        near(cf["rotation"], rot(centers).as_matrix(), 2e-7)
        near(t, wn["native_time_s"])
        host = wn["observed_host_monotonic_s"]
        assert np.all(np.diff(host) > 0)
        assert np.array_equal(ck["frame_id"], np.arange(102))
        near(ck["camera_phase_s"], phase)
        near(ck["event_native_s"], event)
        near(ck["center_native_s"], centers)
        near(ck["subframe_weights"], np.full(24, 1 / 24))
        ms = np.array([r["exposure_ms"] for r in rows])
        sub = centers[:, None] + FRACTION[None] * ms[:, None] / 1000
        near(ck["exposure_ms"], ms)
        near(ck["subframe_native_s"], sub)
        for key, moment in [
            ("open", centers - ms / 2000),
            ("close", centers + ms / 2000),
            ("center", centers),
        ]:
            near(ck[key + "_native_s"], moment)
            near(ck[key + "_observed_host_s"], np.interp(moment, t, host))
            near(ck[key + "_scheduled_host_s"], ck["epoch_host_s"] + moment)
        lock = np.floor((centers - 0.020) * 200 + 1e-8) / 200
        near(ck["requested_lock_native_s"], centers - 0.020)
        near(ck["cutoff_native_s"], lock)
        near(ck["program_called_native_s"], np.maximum(0.0, lock))
        near(
            ck["capture_complete_native_s"],
            t[np.searchsorted(t, centers + ms / 2000 - 1e-9)],
        )
        polls = a.read(vis / "poll-events.json")["ticks"]
        near([q["native_s"] for q in polls], np.arange(175) / 50)
        assert list(ids) == [i for pp in polls for i in pp["consumed_ids"]]
        for pp in polls:
            assert pp["enter_wall_s"] <= pp["exit_wall_s"]
            for ii in pp["consumed_ids"]:
                near(
                    [
                        rows[ii]["poll_enter_wall_s"],
                        rows[ii]["poll_exit_wall_s"],
                        rows[ii]["ack_native_s"],
                    ],
                    [pp["enter_wall_s"], pp["exit_wall_s"], pp["native_s"]],
                )
        outcomes = verify_program(state, cam, (raw, enh), centers, seen, t, host)
        epoch = float(ck["epoch_host_s"])
        ack = ck["ack_host_s"]
        own = 1000 * (ack - np.interp(centers, t, host))
        common = 1000 * (ack - np.interp(nom, t, host))
        near(own, ck["observed_center_to_ack_ms"], 1e-7)
        det = MixtureDetector()
        found = []
        early = []
        for i, (r, c) in enumerate(zip(rows, centers, strict=True)):
            assert (
                r["frame_id"] == i
                and r["sealed"]
                and r["payload_bytes"] == enh[i].nbytes
            )
            near(
                [r["center_s"], r["open_s"], r["close_s"], r["complete_native_s"]],
                [
                    c,
                    c - ms[i] / 2000,
                    c + ms[i] / 2000,
                    ck["capture_complete_native_s"][i],
                ],
            )
            assert a.sha(raw[i]) == r["raw_sha"] and a.sha(enh[i]) == r["enhanced_sha"]
            verdict = det(enh[i])
            assert all(r[k] == x for k, x in verdict.items())
            if verdict["decision"] == "stop":
                found.append(i)
                if kind == "go" or sub[i, -1] < event:
                    early.append(i)
            if r["ack_wall_s"] is not None:
                near(
                    [
                        ck["publish_host_s"][i],
                        ck["consumed_host_s"][i],
                        ck["ack_native_s"][i],
                        ack[i],
                    ],
                    [
                        r["publish_before_wall_s"],
                        r["poll_wall_s"],
                        r["ack_native_s"],
                        r["ack_wall_s"],
                    ],
                )
                assert (
                    r["consumer_rgb_sha256"] == r["enhanced_sha"]
                    and r["decision_wall_monotonic_s"]
                    <= r["publish_before_wall_s"]
                    <= r["poll_wall_s"]
                    <= r["ack_wall_s"]
                    <= r["motor_copy_begin_wall_s"]
                    <= r["motor_copy_end_wall_s"]
                )
        first = found[0] if found else None
        m = a.motor(folder, ctrl, bus, arm, spec, branch, first, rows)
        red_i = int(np.flatnonzero(sub[:, -1] >= event)[0])
        nominal_id = spec["signal_frame"]
        want = {nominal_id - 1, nominal_id, nominal_id + 1, red_i - 1, red_i, red_i + 1}
        if first is not None:
            want.add(first)
        if kind == "stop" and first is None:
            want.update(range(red_i, 102))
        world = a.LampWorld(spec["scene_seed"], kind, event)
        details = {
            str(i): probe(
                world,
                spec["scene_seed"],
                i,
                ms[i],
                centers[i],
                interp,
                rot,
                kind,
                event,
                rows[i],
                raw[i],
            )
            for i in sorted(want)
        }
        w = a.read(folder / "wall-clock.json")
        near(w["native_event_s"], event)
        j = np.searchsorted(t, event - 1e-10)
        hix = [j, j] if abs(t[j] - event) < 1e-9 else [j - 1, j]
        bounds = host[hix]
        near(ck["event_observed_host_bracket_s"], bounds)
        first_act = None
        if first is not None:
            q = ctrl["actual_stop_write"]
            stamp = q["host_monotonic_s"]
            first_act = dict(
                frame=first,
                tick=m["first_stop_tick"],
                native_s=q["native_s"],
                native_from_event_ms=1000 * (q["native_s"] - event),
                host_from_event_ms=[
                    1000 * (stamp - bounds[1]),
                    1000 * (stamp - bounds[0]),
                ],
                center_observed_to_motor_ms=own[first],
                zero_center_observed_to_motor_ms=common[first],
                actor_sha=q["actor_sha256"],
            )

        def encode(x):
            return [float(n) if np.isfinite(n) else None for n in x]

        geo = a.geometry(folder, t, p, state["cq"])
        return dict(
            arm=arm,
            kind=kind,
            phase_s=phase,
            event_s=event,
            program=[q[0] for q in outcomes],
            overrides=[i for i, kv in enumerate(outcomes) if kv[1]],
            stream_frames=102,
            complete_acks=len(ids),
            geometric_witness=geo,
            first_exposure_after_event=red_i,
            response=first_act,
            early_false=early,
            probed=details,
            own_observed_ms=encode(own),
            zero_observed_ms=encode(common),
            own_scheduled_ms=encode(1000 * (ack - epoch - centers)),
            zero_scheduled_ms=encode(1000 * (ack - epoch - nom)),
            max_forward_m=v.advance(state, event),
            observer_receipt_s=seen["sim_s"] if seen else None,
        ), state


def prefix(x, y, both, same_phase, same_material, event, exact_exposure=False):
    physical = v.prefix(
        {k: w for k, w in x.items() if k != "rows"},
        {k: w for k, w in y.items() if k != "rows"},
    )
    cut = physical["until_s"]
    if physical["motor_repeat"]:
        assert np.array_equal(x["act"], y["act"]) and np.array_equal(x["jt"], y["jt"])
    matching = []
    different = []
    after = []
    if both and same_phase:
        for i, (l, r) in enumerate(zip(x["rows"], y["rows"], strict=True)):
            if max(l["close_s"], r["close_s"]) > cut + 1e-9:
                continue
            assert l["center_s"] == r["center_s"]
            matched = l["exposure_ms"] == r["exposure_ms"]
            if exact_exposure:
                assert matched, (i, "exposure mismatch")
            if not matched:
                continue
            identical = (
                l["raw_sha"] == r["raw_sha"] and l["enhanced_sha"] == r["enhanced_sha"]
            )
            if same_material or max(l["close_s"], r["close_s"]) <= event + 1e-9:
                assert identical, (i, "prior RGB or identical stimulus mismatch")
            if identical:
                matching.append(i)
            else:
                different.append(i)
            if (min(l["open_s"], r["open_s"]) >= event) and identical:
                after.append(i)
    return dict(
        physical_to_s=float(cut),
        all_motor_equal=physical["motor_repeat"],
        identical_rgb=len(matching),
        different_common_rgb=different,
        identical_after_event=len(after),
    )


def run_group(arg):
    cv2.setNumThreads(1)
    route, branch = arg
    spec = next(z for z in D["clips"] if z["clip_id"] == route)
    event = spec["signal_s"]
    states = {}
    cases = {}
    for arm in D["arms"]:
        for kind in ("stop", "go"):
            cases[arm + "/" + kind], states[arm + "/" + kind] = live(
                spec, branch, arm, kind
            )
    pairs = {}
    for l, r in combinations(states, 2):
        la, lk = l.split("/")
        ra, rk = r.split("/")
        pairs[l + ":" + r] = prefix(
            states[l], states[r], True, la[1] == ra[1], lk == rk, event, la == ra
        )
    old = {}
    for kind in ("stop", "go"):
        fol = OLD / "cases" / f"{route}-{branch}-S-{kind}"
        x = v.physical_state(fol)
        x["rows"] = a.read(fol / "vision/camera.json")["frames"]
        old[kind] = prefix(x, states["S0/" + kind], True, True, True, event, True)
    cal = []
    matched = {}
    for dose in D["calibration_doses_ms"]:
        q, st = v.calibration(spec, branch, dose)
        cal.append(q)
        for key, val in cases.items():
            tick = val["response"]["tick"] if val["response"] is not None else None
            if tick == q["tick"]:
                assert prefix(states[key], st, False, False, False, event)[
                    "all_motor_equal"
                ]
                matched[key] = dose
    base = cal[0]["advance_m"]
    bad = next(
        (i for i, q in enumerate(cal[:-1]) if q["advance_m"] - base > 0.05 + 1e-9),
        len(cal) - 1,
    )
    last = cal[bad - 1]["tick"]
    omit = cal[-1]["advance_m"] - base
    for k, val in cases.items():
        act = val["response"]
        val["calibration_dose"] = matched.get(k)
        val["excess_m"] = val["max_forward_m"] - base
        good = bool(
            val["kind"] == "stop"
            and act
            and not val["early_false"]
            and val["probed"][str(act["frame"])]["red_visible_samples"] > 0
        )
        val["correct"] = good if val["kind"] == "stop" else not val["early_false"]
        val["timely"] = bool(
            good
            and k in matched
            and omit > 0.05
            and act["tick"] <= last
            and val["excess_m"] <= 0.05 + 1e-9
        )
    return dict(
        route=route,
        branch=branch,
        matched_pairs=pairs,
        old_S0=old,
        calibration=cal,
        last_safe_tick=last,
        omit_excess_m=omit,
        by_case=cases,
    )


def safe_group(arg):
    try:
        return run_group(arg)
    except Exception:
        import traceback

        return dict(route=arg[0], branch=arg[1], error=traceback.format_exc())


def aggs(group, field):
    vals = np.array([np.inf if v is None else v for z in group for v in z[field]])
    val = float(np.quantile(vals, 0.95, method="inverted_cdf"))
    return dict(
        n=len(vals),
        under_33p333=int(sum(vals <= 100 / 3)),
        p95_ms=val if np.isfinite(val) else None,
    )


def main():
    arms = D["arms"]
    paths = [ROOT / "cases" / "-".join(a) for a in D["order"]]
    assert len(paths) == 32 and all(
        (p / "finished.txt").exists() or (p / "failed.txt").exists() for p in paths
    ), "Not all 32 are closed"
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "independent-freeze.sha256"],
        cwd=ROOT,
        check=True,
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        groups = list(pool.map(safe_group, D["assignments"]))
    valid = [g for g in groups if "error" not in g]
    stats = {}
    for arm in arms:
        cells = [
            v for g in valid for k, v in g["by_case"].items() if k.split("/")[0] == arm
        ]
        stats[arm] = dict(
            correct_stop=sum(z["correct"] for z in cells if z["kind"] == "stop"),
            timely_stop=sum(z["timely"] for z in cells),
            false_go=sum(not z["correct"] for z in cells if z["kind"] == "go"),
            actual_acks=sum(z["complete_acks"] for z in cells),
            **{
                field: aggs(cells, field) if cells else None
                for field in [
                    "own_observed_ms",
                    "zero_observed_ms",
                    "own_scheduled_ms",
                    "zero_scheduled_ms",
                ]
            },
        )
    out = dict(
        planned=32,
        complete_sources=len(valid) * 8,
        causal_sensor_threshold=a.calibrate(),
        groups=groups,
        arms=stats,
    )
    (ROOT / "independent-result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            dict(
                routes=len(valid),
                errors=[g for g in groups if "error" in g],
                arms=stats,
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )
    if len(valid) != 4:
        sys.exit(1)
    lines = [
        "# Независимая проверка изменения фазы камеры",
        "",
        "В таблице указан первый реальный кадр, вызвавший торможение, и возраст внешнего события к действительной записи 12D на нативных часах. В круглых скобках указан номер 50-Гц такта. Не сработавшие ветви входят в знаменатель.",
        "",
        "| Движение | S0 | S6 | P0 | P6 | Последний допустимый такт |",
        "|---|---|---|---|---|---|",
    ]
    for g in valid:

        def show(arm):
            c = g["by_case"][arm + "/stop"]
            r = c["response"]
            p = c["probed"][str(c["first_exposure_after_event"])]
            return (
                "пропуск"
                if r is None
                else f"f{r['frame']}, {r['native_from_event_ms']:.1f} мс ({r['tick']})"
            ) + f", {p['red_area_min']}–{p['red_area_max']} пикс."

        lines.append(
            "| "
            + " | ".join(
                [g["route"] + "/" + g["branch"]]
                + [show(k) for k in ("S0", "S6", "P0", "P6")]
                + [str(g["last_safe_tick"])]
            )
            + " |"
        )
    lines += [
        "",
        "Площадь посчитана по истинным оптическим лучам в красных подвыборках первой затронутой экспозиции. Обе политики использовали одинаковое сенсорное восстановление и детектор. Только P имела упреждающий пакет. Центры камеры менялись на 6 мс при неизменном внешнем свете и прежней сетке акторов.",
        "",
        "| Поток | STOP правильно / в допуске из 4 | Ложные GO из 4 | ACK из 816 | p95 от своего / общего центра, мс | В 33⅓ мс от своего / общего центра |",
        "|---|---|---|---|---|---|",
    ]
    for arm, z in stats.items():
        own, common = z["own_observed_ms"], z["zero_observed_ms"]
        lines.append(
            f"| {arm} | {z['correct_stop']} / {z['timely_stop']} | {z['false_go']} | {z['actual_acks']} | {own['p95_ms']:.3f} / {common['p95_ms']:.3f} | {own['under_33p333']} / {common['under_33p333']} |"
        )
    lines += [
        "",
        "На четырёх маршрутах проверены 3264 запланированных RGB и 5568 12D записей, 24 временные выборки каждой экспозиции и 16 целиком зелёных контролей по 102 решения. Возраст отсутствующего ACK равен бесконечности. Криптографическое совпадение RGB и сенсорно-моторных префиксов, фактические времена отдельных реакций, площади в 24 подвыборках, физический путь, калибровка +5 см и оба настольных отсчёта приведены в independent-result.json. Вывод относится к четырём заранее названным повторно использованным движениям.",
    ]
    (ROOT / "INDEPENDENT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
