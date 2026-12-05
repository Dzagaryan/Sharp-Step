"""Paired pre-event A/A clock checks on two physically executed Go2 experiments."""
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCES = ("north-star-phase-edge-transfer-v1", "north-star-early-phase-live-v1")


def read(path):
    return json.loads(path.read_text())


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def p95(x):
    assert len(x)
    return float(np.partition(x, math.ceil(.95*len(x))-1)[math.ceil(.95*len(x))-1])


def prefix(run, spec, arm, kind):
    case, = (run / "cases").glob(f"{spec['clip_id']}-*-{arm}-{kind}")
    wall = read(case / "wall-clock.json")
    cam = read(case / "vision/camera.json")["frames"]
    cue = spec["signal_s"]
    take = [i for i, row in enumerate(cam) if row["close_s"] < cue]
    assert take == list(range(len(take)))
    physical = {}
    for filename, key, fields in (
        ("actual-actions.npz", "applied_s", ("raw_actor_12", "processed_joint_targets_12", "command_body_3")),
        ("body-truth.npz", "time_s", ("root_pos_w", "root_quat_wxyz", "lin_vel_w")),
    ):
        with np.load(case / filename) as a:
            keep = a[key] < cue
            physical[key] = digest(a[key][keep])
            for field in fields:
                physical[field] = digest(a[field][keep])
    with np.load(case / "vision/motor-rgb.npz") as rgb, np.load(case / "actual-actions.npz") as motor:
        ids, frames = rgb["frame_id"], rgb["enhanced_rgb"]
        tick_time = motor["applied_s"]
        actual = motor["raw_actor_12"]
        host_time = motor["applied_host_monotonic_s"]
        optical, ages, ticks = [], [], []
        for i in take:
            row = cam[i]
            assert i == row["frame_id"]
            optical.append([row[k] for k in ("center_s", "open_s", "close_s", "exposure_ms",
                                               "raw_sha", "enhanced_sha", "decision")])
            if row["ack_native_s"] is None:
                assert i not in ids
                ages.append(float("inf"))
                ticks.append(None)
                continue
            idx = int(np.searchsorted(ids, i))
            assert ids[idx] == i and digest(frames[idx]) == row["consumer_rgb_sha256"] == row["enhanced_sha"]
            j = round(row["ack_native_s"]*50)
            assert abs(tick_time[j]-row["ack_native_s"]) < 1e-8 and digest(actual[j]) == row["ack_actor_sha256"]
            assert abs(row["ack_wall_s"] - host_time[j]) < 1e-8
            ages.append(1000*(host_time[j]-wall["epoch_monotonic_s"]-(i+.5)/30))
            ticks.append(j)
    return physical, optical, np.asarray(ages), ticks


def label_swaps(pairs):
    # The exchange unit is the complete route, never an individual video frame.
    deltas = []
    for flags in itertools.product((0,1), repeat=len(pairs)):
        a = np.concatenate([pair[k] for k,pair in zip(flags,pairs,strict=True)])
        b = np.concatenate([pair[1-k] for k,pair in zip(flags,pairs,strict=True)])
        deltas.append(p95(a)-p95(b))
    assert np.isfinite(deltas).all()
    np.testing.assert_allclose(deltas, -np.array(deltas[::-1]), atol=1e-10)
    half = float(np.quantile(np.abs(deltas), .95, method="higher"))
    return dict(count=len(deltas), symmetric95_ms=[-half,half], max_abs_ms=float(np.max(np.abs(deltas))),
                fraction_abs_at_least_5=float(np.mean(np.abs(deltas)>=5)))


def measure(run):
    design = read(run/"design.json")
    result = {}
    for arm in design["arms"]:
        routes, pairs = {}, []
        for spec in design["clips"]:
            stop = prefix(run,spec,arm,"stop")
            go = prefix(run,spec,arm,"go")
            assert stop[:2] == go[:2], (spec["clip_id"], arm, "nonidentical physical or optical prefix")
            counts = dict(earlier=0, same=0, later=0, missing=0)
            for st, gt in zip(stop[3],go[3],strict=True):
                k = "missing" if st is None or gt is None else "earlier" if st<gt else "later" if st>gt else "same"
                counts[k] += 1
            a, b = stop[2], go[2]
            pairs.append((a,b))
            routes[spec["clip_id"]] = dict(frames=len(a), slots=counts, p95_stop_ms=p95(a),
                   p95_go_ms=p95(b), delta_ms=p95(a)-p95(b))
        counts = {k:sum(r["slots"][k] for r in routes.values()) for k in counts}
        stop = p95(np.concatenate([a for a,b in pairs]))
        go = p95(np.concatenate([b for a,b in pairs]))
        ds = [v["delta_ms"] for v in routes.values()]
        result[arm] = dict(routes=routes, pairs=sum(len(a) for a, b in pairs), slots=counts,
            routes_any_slot_change=sum(v["slots"]["earlier"]+v["slots"]["later"]>0 for v in routes.values()),
            routes_any_p95_difference=sum(x!=0 for x in ds), route_delta_range_ms=[min(ds),max(ds)],
            p95_stop_ms=stop,p95_go_ms=go,delta_ms=stop-go,label_swaps=label_swaps(pairs))
    return result


def main():
    data = {src:measure(ROOT.parent/src) for src in SOURCES}
    (ROOT/"results.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    text = [
        "# Часы для одинаковых кадров при повторном исполнении",
        "",
        "В таблице сравниваются одинаковые до внешнего сигнала потоки каждого метода с самим собой. "
        "Знак разности времён рассчитан как p95 в назначении будущего STOP минус p95 в назначении будущего GO. "
        "В последнем столбце показаны 95%-я граница абсолютной разницы и максимум при всех обменах меток целых маршрутов. "
        "За ориентир проекта принимается выигрыш 5 мс.",
        "",
        "| Архив, сборка | Маршруты | Пары кадров | STOP-такт раньше / тот же / позже / пропуски | Маршрутов с изменившимся тактом | p95 STOP / GO, мс | Δ по маршрутам, мин…макс, мс | 95% / макс. при обменах, мс |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    fmt=lambda x:f"{x:.3f}".replace(".",",")
    for src,arms in data.items():
        for arm,v in arms.items():
            label = "Новые 12" if src == SOURCES[0] else "Разработка"
            swaps = v["label_swaps"]
            nr = len(v["routes"])
            counts = " / ".join(map(str,v["slots"].values()))
            lo,hi=v["route_delta_range_ms"]
            text.append(f"| {label}, {arm} | {nr} | {v['pairs']} | {counts} | {v['routes_any_slot_change']}/{nr} | "
                        f"{fmt(v['p95_stop_ms'])} / {fmt(v['p95_go_ms'])} | {fmt(lo)}…{fmt(hi)} | "
                        f"{fmt(swaps['symmetric95_ms'][1])} / {fmt(swaps['max_abs_ms'])} |")
    null_s = data[SOURCES[0]]["S0"]
    null_e = data[SOURCES[0]]["E6"]
    dev = data[SOURCES[1]]["P0"]
    text += ["", f"При 12 независимых движениях максимальные изменения общего p95 при обмене меток равны "
             f"{fmt(null_s['label_swaps']['max_abs_ms'])} мс для S0 и {fmt(null_e['label_swaps']['max_abs_ms'])} мс для E6. "
             f"На отдельных маршрутах разности дошли до 7,75 мс. На двух разработочных состояниях у P0 уже "
             f"получилось {fmt(abs(dev['delta_ms']))} мс разницы для одинаковых предсобытийных изображений. "
             "Единичный моторный тик или измеренный выигрыш 5 мс на такой малой группе сам по себе недостаточен "
             "для вывода об эффекте команды."]
    text += ["","Для каждого зачтённого кадра проверены сумма доставленного полного RGB, метка применения и сумма реального "
             "12-мерного актора. До смены сигнала совпали физические состояния на общей сетке, значения команд, "
             "выдержки, изображения, решения и времена съёмки. При обменах меток направления берутся сразу для всего маршрута. "
             "Изменение такта при идентичном входе даёт оценку повторяемости стенда. Для заявлений о преимуществе метода "
             "требуется отдельное случайно упорядоченное сопоставление методов по независимым движениям.",
             "", "[Протокол](REGISTRATION.md) · [Данные по каждому маршруту](results.json) · [Код независимой сверки](audit.py)"]
    (ROOT/"README.md").write_text("\n".join(text)+"\n")


if __name__ == "__main__":
    main()
