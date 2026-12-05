"""Frozen paired discovery scorer. Only terminal assignments can unlock any case."""
import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.sched_setaffinity(0, set(range(26, 32)))
ROOT = Path(__file__).resolve().parent
CONTROL = ROOT.parents[1] / "control_gs"
sys.path.insert(0, str(CONTROL))
import cv2
import numpy as np
from scipy.stats import t
import replay_sustained_inputs
import score_sustained

cv2.setNumThreads(1)
C, S = "motion_c-photon_c", "motion_s-photon_s"
N = 900


def atomic(path, data):
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    tmp.write_text(data)
    tmp.replace(path)


def dumps(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lower95(values):
    n = len(values)
    return float(np.mean(values) - t.ppf(.95, n - 1) * np.std(values, ddof=1) / math.sqrt(n))


def paired_stat(pairs):
    bounds, observed = [], []
    for c, s in pairs:
        lo_c, hi_c = (0., 2.) if c is None else (c, c)
        lo_s, hi_s = (0., 2.) if s is None else (s, s)
        bounds.append([lo_s - hi_c, hi_s - lo_c])
        if c is not None and s is not None:
            observed.append(s - c)
    full = len(observed) == len(pairs)
    lower = lower95(observed) if full and len(observed) > 1 else None
    return dict(assigned_pairs=len(pairs), valid_pairs=len(observed),
                gain_bounds_px=np.mean(bounds, axis=0).tolist(),
                mean_gain_px=float(np.mean(observed)) if full else None,
                sd_paired_px=float(np.std(observed, ddof=1)) if full and len(observed)>1 else None,
                one_sided_lower95_px=lower, primary_confirmed=bool(lower is not None and lower > 0),
                descriptive_mean_at_least_020=bool(np.mean(observed) >= .020) if full else None)


def acquire(args):
    clip, arm, spec, design, version = args
    case = ROOT / "cases" / f"{clip}-{arm}"
    cache = ROOT / "scores" / f"{clip}-{arm}.json"
    failed = case / "failed-exit-code.txt"
    identity = dict(inputs=score_sustained.source_identity(case), terminal=digest(case / "load-after.txt"),
                    failed=failed.read_text().strip() if failed.is_file() else None, scorer=version)
    if cache.exists():
        old = json.loads(cache.read_text())
        if old["identity"] == identity:
            return old
    row = dict(route=clip, arm=arm, identity=identity, valid_primary=False, common_pixels=None)
    if failed.is_file():
        row.update(status="acquisition_failed", reason=identity["failed"])
    else:
        try:
            row.update(score_sustained.score(case, spec, arm, design), status="scored")
            metrics = row["quality"]["methods"]["output"]
            reasons = []
            if not row["physics"]["geometry_and_reset_pass"] or row["quality"]["invalid_depth_frames"]:
                reasons.append("geometry_or_reset")
            if not metrics["eligible"] or metrics["endpoint_px192"] is None:
                reasons.append("no_track_support")
            elif not (0 <= metrics["endpoint_px192"] <= 2):
                reasons.append("EPE outside registered range")
            row.update(valid_primary=not reasons, reason=", ".join(reasons))
        except Exception as exc:
            row.update(status="integrity_failure", reason=f"{type(exc).__name__}: {exc}")
        if arm == C:
            try:
                row["common_pixels"] = replay_sustained_inputs.score(case)
            except Exception as exc:
                row["common_pixel_error"] = f"{type(exc).__name__}: {exc}"
    atomic(cache, dumps(row))
    print(clip, arm, row["status"], flush=True)
    return row


def endpoint(row):
    return row["quality"]["methods"]["output"]["endpoint_px192"] if row["valid_primary"] else None


def complete_mean(values, required):
    return float(np.mean(values)) if len(values) == required and all(v is not None for v in values) else None


def aggregate(rows, order):
    by = {(r["route"], r["arm"]):r for r in rows}
    paired, route_table, direct, gains_psnr, gains_retention = [], [], [], [], []
    for clip in order:
        c, s = by[clip,C], by[clip,S]
        ce, se = endpoint(c), endpoint(s)
        paired.append((ce,se))
        route_table.append(dict(route=clip, epe_c=ce, epe_s=se,
                                gain_px=se-ce if ce is not None and se is not None else None,
                                c_error=c.get("reason"), s_error=s.get("reason")))
        replay = c["common_pixels"]
        if c["valid_primary"] and replay and replay["identical_candidate_frame_hashes"] == N:
            direct.append(replay)
        if ce is not None and se is not None:
            cm, sm = [r["quality"]["methods"]["output"] for r in (c,s)]
            if cm["psnr_db"] is not None and sm["psnr_db"] is not None:
                gains_psnr.append(cm["psnr_db"]-sm["psnr_db"])
            gains_retention.append(cm["retention_fraction"]-sm["retention_fraction"])
    arms = {}
    for arm in (C,S):
        assigned = [by[clip,arm] for clip in order]
        a = score_sustained.summarize_arm(assigned)
        verified = [v for r in assigned if r["status"] == "scored" for v in r["age_ms_unused_null"]]
        finite = [v for v in verified if v is not None]
        total = len(assigned)*N
        # Missing/integrity-failed assignments count as having no verified on-time actions.
        a["all_assigned_ontime_fraction"] = a["within_period"] / total
        a["all_assigned_p95_ms_unverified_as_infinite"] = score_sustained.q95(finite+[np.inf]*(total-len(finite)))
        a["verified_applied_ages"] = len(finite)
        a["valid_primary_routes"] = sum(r["valid_primary"] for r in assigned)
        arms[arm] = a
    p = paired_stat(paired)
    n = len(order)
    psnr = complete_mean(gains_psnr,n)
    return dict(primary=p, routes=route_table, arms=arms,
                secondary=dict(mean_route_psnr_gain_c_over_s_db=psnr,
                    descriptive_psnr_meets_minus_point_one=(psnr>=-.10 if psnr is not None else None),
                    mean_route_retention_gain_c_over_s=complete_mean(gains_retention,n),
                    common_pixel_valid_routes=len(direct),
                    common_pixel_sha_matches=sum(v["identical_candidate_frame_hashes"] for v in direct),
                    common_pixel_sha_matches_all_replays=sum(r["common_pixels"]["identical_candidate_frame_hashes"]
                        for r in rows if r["common_pixels"]),
                    common_pixel_expected_hashes=n*N,
                    common_pixel_epe_gain_s_minus_c=complete_mean([v["endpoint_gain_px"] for v in direct],n),
                    common_pixel_psnr_gain_c_minus_s=complete_mean([v["psnr_gain_db"] for v in direct],n)))


def fmt(v):
    return "—" if v is None else f"{v:.5f}"


def markdown(report):
    p, d = report["primary"], report["secondary"]
    msg = ["# Репликация на 25 парных 30-секундных маршрутах","",
           f"Условие положительного первичного результата {'выполнено' if p['primary_confirmed'] else 'не выполнено'}. "
           f"Пригодны {p['valid_pairs']} из {p['assigned_pairs']} назначенных пар. "
           f"Среднее маршрутных EPE(S) − EPE(C) {fmt(p['mean_gain_px'])} px, "
           f"односторонняя нижняя 95%-я t-граница {fmt(p['one_sided_lower95_px'])} px при ширине 192. "
           f"Допустимый диапазон среднего с учётом пропусков [{fmt(p['gain_bounds_px'][0])}, {fmt(p['gain_bounds_px'][1])}] px. "
           "При пропусках каждый неизвестный EPE принимает значения [0, 2] px. 0,020 px служит описательным ориентиром.","",
           "| Сборка | Пригодны | Опорных треков | Удержано | PSNR, дБ | Записано действий | В пределах 33,33 мс | p95 возраста, мс |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, arm in (("C",C),("S",S)):
        a = report["arms"][arm]
        m = a["mean_route_quality"]["output"]
        msg.append(f"| {name} | {a['valid_primary_routes']}/25 | {m['eligible_tracks']} | {m['retained_tracks']} | {fmt(m['psnr_db'])} | {a['n_applied']}/{a['assigned_centers']} | {a['within_period']}/{a['assigned_centers']} | {fmt(a['all_assigned_p95_ms_unverified_as_infinite'])} |")
    msg.extend(["",f"На одинаковых шумных кадрах и маршрутах C проверены {d['common_pixel_sha_matches']} из {d['common_pixel_expected_hashes']} хешей в пригодных сериях. Средняя разница EPE(S) − EPE(C) {fmt(d['common_pixel_epe_gain_s_minus_c'])} px. В замкнутом контуре средняя разница удержания C − S {fmt(d['mean_route_retention_gain_c_over_s'])}, PSNR {fmt(d['mean_route_psnr_gain_c_over_s_db'])} дБ. Проверка интервала для основного эффекта использует одну разность на маршрут.",
                "", "Возраст отсчитан от запланированного центра кадра до фактической записи действия. По всем 22 500 назначениям каждой сборки неиспользованным и непроверенным кадрам присвоен бесконечный возраст. Индивидуальный срок моторного действия для этих манёвров пока не откалиброван.",
                "", "Показатели всех назначений, интервалы при пропусках и диагностика каждого маршрута сохранены в [summary.json](summary.json).",""])
    return "\n".join(msg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        assert paired_stat([(.2,.3)]*25)["primary_confirmed"]
        assert not paired_stat([(.3,.2)]*25)["primary_confirmed"]
        assert np.allclose(paired_stat([(None,.3),(.5,None)])["gain_bounds_px"],[-1.1,.9])
        assert not paired_stat([(None,None)]*25)["primary_confirmed"]
        print("synthetic checks passed")
        return
    design = json.loads((ROOT/"design.json").read_text())
    specs = {r["clip_id"]:r for r in design["clips"]}
    order = list(specs)
    expected = {(clip,arm) for clip in order for arm in (C,S)}
    assignments = [tuple(k) for k in design["order"]]
    assert len(order)==25 and len(assignments)==50 and set(assignments)==expected and design["frames"]==N
    if not all((ROOT/"cases"/f"{clip}-{arm}"/"load-after.txt").is_file() for clip,arm in assignments):
        raise SystemExit("Awaiting all 50 terminal load-after.txt markers")
    version = {path.name:digest(path) for path in (Path(__file__), ROOT/"design.json", CONTROL/"score_sustained.py", CONTROL/"replay_sustained_inputs.py")}
    (ROOT/"scores").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(acquire, [(clip,arm,specs[clip],design,version) for clip,arm in assignments]))
    result = dict(format="sharpstep-sustained-discovery-scoring-v1", provenance=version,
                  cases={f"{r['route']}/{r['arm']}":r for r in rows}, **aggregate(rows,order))
    atomic(ROOT/"summary.json",dumps(result))
    atomic(ROOT/"README.md",markdown(result))


if __name__ == "__main__":
    main()
