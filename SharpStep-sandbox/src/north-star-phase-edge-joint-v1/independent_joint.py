"""Independent closed-loop replication of two frozen classifiers on phase-6 sensor RGB."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parent
PH = ROOT.parent / "north-star-phase-live-v1"
sys.path.insert(0, str(PH))
import independent_phase as p
import numpy as np
from pixel_detector import PixelDetector
from mixture import MixtureDetector
import lamp_detector, mixture, pixel_detector, edge

D = p.a.read(ROOT / "design.json")
TH = 16.41097101641468


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def joint_live(spec, branch, arm, material):
    policy = MixtureDetector if arm == "S6" else lambda: PixelDetector(TH)
    folder = ROOT / "cases" / f"{spec['clip_id']}-{branch}-{arm}-{material}"
    cam = p.a.read(folder / "vision/camera.json")
    rows = cam["frames"]
    sources = [Path(mixture.__file__), Path(lamp_detector.__file__)]
    if arm == "E6":
        sources += [
            Path(pixel_detector.__file__),
            Path(edge.__file__),
            p.OLD / "threshold.json",
        ]
    expected = {q.name: digest(q) for q in sources}
    assert (
        cam["detector"] == arm
        and cam["classifier_sources"] == expected
        and cam["detector_threshold"] == (None if arm == "S6" else TH)
    )
    assert (
        cam["base_rgb_detector_sha256"] == expected["mixture.py"]
        and cam["rgb_detector_sha256"]
        == expected["mixture.py" if arm == "S6" else "pixel_detector.py"]
    )
    with (
        patch.object(p, "ROOT", ROOT),
        patch.object(p, "D", D),
        patch.object(p, "MixtureDetector", policy),
    ):
        data, st = p.live(spec, branch, arm, material)
    if arm == "E6":
        with np.load(folder / "vision/camera.npz") as f:
            rgb = f["enhanced_rgb"]
        obj = policy()
        base = MixtureDetector()
        for i, frame in enumerate(rgb):
            z = obj(frame)
            b = base(frame)
            assert (
                obj.capture.calls == i + 1
                and obj.capture.last == b
                and z["base"] == b["decision"]
            )
        extra = ["score", "anchor_frame", "base"]
    else:
        extra = []
    ref = spec["signal_frame"]
    sl = range(ref - 1, ref + 3)
    data["event_decisions"] = [
        {
            k: rows[i][k]
            for k in [
                "frame_id",
                "decision",
                "red_component_px",
                "green_component_px",
                "associated_panel_px",
            ]
            + extra
        }
        for i in sl
    ]
    return data, st


def group(g):
    p.cv2.setNumThreads(1)
    route, branch = g
    spec = next(z for z in D["clips"] if z["clip_id"] == route)
    event = spec["signal_s"]
    cases = {}
    states = {}
    for arm in D["arms"]:
        for m in ("stop", "go"):
            k = arm + "/" + m
            cases[k], states[k] = joint_live(spec, branch, arm, m)
    pairs = {}
    for x, y in combinations(cases, 2):
        pairs[x + ":" + y] = p.prefix(
            states[x],
            states[y],
            True,
            True,
            x.split("/")[1] == y.split("/")[1],
            event,
            True,
        )
    hist = {}
    for m in ("stop", "go"):
        q = PH / "cases" / f"{route}-{branch}-S6-{m}"
        s = p.v.physical_state(q)
        s["rows"] = p.a.read(q / "vision/camera.json")["frames"]
        hist[m] = p.prefix(states["S6/" + m], s, True, True, True, event, True)
    cal = []
    matched = {}
    for dose in D["calibration_doses_ms"]:
        q, st = p.v.calibration(spec, branch, dose)
        cal.append(q)
        for key, val in cases.items():
            act = val["response"]
            if (act["tick"] if act else None) == q["tick"]:
                assert p.prefix(states[key], st, False, False, False, event)[
                    "all_motor_equal"
                ]
                matched[key] = dose
    base = cal[0]["advance_m"]
    idx = next(
        (i for i, q in enumerate(cal[:-1]) if q["advance_m"] - base > 0.05 + 1e-9),
        len(cal) - 1,
    )
    last = cal[idx - 1]["tick"]
    omit = cal[-1]["advance_m"] - base
    for k, val in cases.items():
        act = val["response"]
        val["calibration_dose"] = matched.get(k)
        val["excess_m"] = val["max_forward_m"] - base
        proper = bool(
            act
            and not val["early_false"]
            and val["probed"][str(act["frame"])]["red_visible_samples"] > 0
        )
        val["correct"] = proper if val["kind"] == "stop" else not val["early_false"]
        val["timely"] = bool(
            val["kind"] == "stop"
            and proper
            and k in matched
            and omit > 0.05
            and act["tick"] <= last
            and val["excess_m"] <= 0.05 + 1e-9
        )
    return dict(
        route=route,
        branch=branch,
        cases=cases,
        paired=pairs,
        previous_S6=hist,
        calibration=cal,
        last_safe_tick=last,
        omit_excess_m=omit,
    )


def safe(g):
    try:
        return group(g)
    except Exception:
        return dict(route=g[0], branch=g[1], error=traceback.format_exc())


def main():
    q = [ROOT / "cases" / "-".join(row) for row in D["order"]]
    assert len(q) == 16 and all(
        (z / "finished.txt").exists() or (z / "failed.txt").exists() for z in q
    )
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "independent-freeze.sha256"],
        cwd=ROOT,
        check=True,
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        groups = list(pool.map(safe, D["assignments"]))
    assert p.a.read(p.OLD / "threshold.json")["threshold"] == TH

    def coerce(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(type(obj).__name__)

    (ROOT / "independent-result.json").write_text(
        json.dumps(
            dict(planned=16, groups=groups, threshold=TH),
            indent=2,
            default=coerce,
            allow_nan=False,
        )
        + "\n"
    )
    for g in groups:
        print(g["route"], g.get("error", "PASS"), flush=True)
    if any("error" in g for g in groups):
        return 1
    lines = [
        "# Независимая проверка совместного изменения времени съёмки и распознавания",
        "",
        "| Движение | Сборка | Первая красная экспозиция, кадр / пикс. | Кадр, такт реакции | От света до мотора, мс | Выкат сверх немедленного, см | В допуске |",
        "|---|---|---|---|---|---|---|",
    ]
    for g in groups:
        for arm in D["arms"]:
            c = g["cases"][arm + "/stop"]
            act = c["response"]
            i = c["first_exposure_after_event"]
            z = c["probed"][str(i)]
            lines.append(
                "| "
                + " | ".join(
                    [
                        g["route"],
                        arm,
                        f"f{i}, {z['red_area_min']}–{z['red_area_max']}",
                        f"f{act['frame']}, {act['tick']}" if act else "пропуск",
                        f"{act['native_from_event_ms']:.3f}" if act else "—",
                        f"{c['excess_m'] * 100:.3f}",
                        "да" if c["timely"] else "нет",
                    ]
                )
                + " |"
            )
    lines += [
        "",
        "Для каждого запланированного потока проверены все 102 фактических центра, оптические подвыборки, обработанные и ранее переданные на мотор RGB, все 174 записи 12D, сенсорная подготовка, замороженные веса и порог. Площади рассчитаны по видимым лучам в интервалах реально красного материала. Все промежуточные числа, общие префиксы до физической развилки, возраст кадров на согласованных часах и калибровки приведены в independent-result.json.",
    ]
    (ROOT / "INDEPENDENT.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
