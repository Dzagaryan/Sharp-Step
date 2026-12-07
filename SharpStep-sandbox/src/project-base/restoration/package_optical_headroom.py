"""Build the longer-shutter companion release after its locked evaluation."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from audit_restoration_timing import MODES, audit as audit_timing
from package_command_value import add_files, add_tree, make_archives, member, sha256, shard, write_download_index
from plot_command_value import save
from replay_optical_headroom import read, replay, verify_checksums


TRACKING = "tracking_gain_px_at_192"
ORACLE = "oracle_headroom_px_at_192"
LOSSES = ("retention_loss_fraction", "psnr_loss_db", "per_seed_p95_loss_ms")
LABELS = {TRACKING: "Joint-target tracking gain", ORACLE: "Exact pose and depth",
          LOSSES[0]: "Tracking retention", LOSSES[1]: "PSNR", LOSSES[2]: "Output p95"}
TERRAINS = {"flat mesh": "flat", "wave height field": "wave", "random height field": "uneven"}


def marks(ax, outcomes, result, scale_by_margin=False):
    for j, key in enumerate(outcomes):
        bounds = result["bounds"][key]
        scale = result["thresholds"][key] if scale_by_margin else 1
        lower, point, upper = [bounds[name] / scale for name in ("lower", "estimate", "upper")]
        color = "#11698b" if key == ORACLE else "#a74418"
        ax.errorbar(point, j, xerr=[[point - lower], [upper - point]], marker="o", color=color, capsize=3)
    ax.set_yticks(list(range(len(outcomes))), [LABELS[key] for key in outcomes])
    ax.invert_yaxis()
    ax.axvline(0, color="#333333", linewidth=1, alpha=.5)
    ax.grid(axis="y", alpha=.18)


def plot(result, folder):
    tracks = [key for key in (TRACKING, ORACLE) if key in result["bounds"]]
    loss = [key for key in LOSSES if key in result["bounds"]]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    if tracks:
        marks(axes[0], tracks, result)
        axes[0].axvline(result["thresholds"][TRACKING], color="#333333", linestyle="--", linewidth=1)
        axes[0].set_xlabel("12-frame endpoint gain (px at width 192)")
    else:
        axes[0].text(.5, .5, "Insufficient eligible seeds\nfor the tracking interval", ha="center", va="center")
        axes[0].set_axis_off()
    marks(axes[1], loss, result, True)
    axes[1].axvline(1, color="#333333", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Loss divided by the allowed loss")
    axes[0].set_title("Tracking and available headroom", loc="left", fontsize=11)
    axes[1].set_title("Quality and latency safeguards", loc="left", fontsize=11)
    figure.suptitle(f"25 ms exposure and 18 ms readout · {result['seeds']} seeds · simultaneous 95% intervals")
    save(figure, folder, "optical-headroom")


def interval(result, key):
    if key not in result["bounds"]:
        return "—"
    bounds = result["bounds"][key]
    return f"{bounds['estimate']:+.4f} [{bounds['lower']:+.4f}, {bounds['upper']:+.4f}]"


def write_reports(result, folder, inputs=None, tracking_contrast=None, timing=None):
    raw_en, raw_ru = "", ""
    if inputs:
        if not inputs["exact_reference_rgb_depth_and_times"] or (inputs["clips"], inputs["seeds"]) != (result["clips"], result["seeds"]):
            raise ValueError("Raw optical input comparison covers a different cohort")
        warp = inputs["median_clip_p95_native_warp_px"]
        nominal, longer = warp["nominal"], warp["longer"]
        loss = inputs["nominal_minus_longer_combined_input_psnr_db"]["mean_improvement"]
        raw_en = (f"\n\nAll paired clips have identical sharp reference images, depths and reference timestamps. The median clip's p95 rolling-shutter displacement "
                  f"rose from {nominal:.2f} to {longer:.2f} px at width 384. Before restoration, the combined input lost {loss:.2f} dB of PSNR on average across runs.")
        raw_ru = (f"\n\nВо всех парах клипов совпали резкие эталоны, глубина и эталонные метки времени. Медиана p95 смещения от построчного считывания "
                  f"по клипам выросла с {nominal:.2f} до {longer:.2f} пикселя при ширине 384. До восстановления входные кадры с обоими искажениями потеряли "
                  f"в среднем по прогонам {loss:.2f} дБ PSNR.")
    compare_en, compare_ru = "", ""
    if tracking_contrast:
        changes = tracking_contrast["differences_longer_minus_nominal"]

        def descriptive(row):
            lo, hi = row["paired_interval_95"]
            return f"{row['mean_improvement']:+.4f} [{lo:+.4f}, {hi:+.4f}]"

        oracle = changes["truth_pose_truth_depth_vs_sensors"]
        joint = changes["joint_targets_vs_sensors"]
        compare_en = (f"\n\nAcross the {oracle['seed_count']} runs with an exact-pose-and-depth result at both shutter settings, the longer shutter increased the "
                      f"oracle's tracking gain by {descriptive(oracle)} px. Across {joint['seed_count']} common runs, the change in joint-target gain was "
                      f"{descriptive(joint)} px. These are descriptive, whole-run paired intervals at normalized width 192.")
        compare_ru = (f"\n\nВ {oracle['seed_count']} прогонах, где точная поза и глубина оценивались при обеих выдержках, более длинная выдержка увеличила "
                      f"выигрыш эталонного метода на {descriptive(oracle)} пикселя. В {joint['seed_count']} общих прогонах изменение выигрыша от заданий суставов "
                      f"составило {descriptive(joint)} пикселя. Это описательные парные интервалы по целым прогонам при приведённой ширине 192.")
    timing_en, timing_ru = "", ""
    if timing:
        modes = next(iter(timing["cases"].values()))
        sensors, joint_targets = (modes[name] for name in MODES)
        timing_en = (f"\n\nFrom decoded-frame readiness to output, pooled p95 was {sensors['p95_ms']:.3f} ms with sensors and "
                     f"{joint_targets['p95_ms']:.3f} ms with joint targets. The longer shutter shifts simulated frame readiness 6.5 ms later. "
                     "The timing origin follows that shift.")
        timing_ru = (f"\n\nОт готовности декодированного кадра до выдачи общий p95 составил {sensors['p95_ms']:.3f} мс с датчиками и "
                     f"{joint_targets['p95_ms']:.3f} мс с заданиями суставов. При более длинной выдержке моделируемая готовность кадра "
                     "наступает на 6.5 мс позже. Отсчёт задержки начинается в этот более поздний момент.")
    if not result["allowed_track_inference"]:
        track_en = "The eligible seed counts did not support a paired tracking verdict."
        track_ru = "Число прогонов с пригодными треками не позволило сделать парный вывод по трекингу."
    elif result["joint_gain_confirmed"]:
        track_en = "The joint-target method met the practical tracking criterion with all safeguards."
        track_ru = "Вариант с заданиями суставов достиг практического порога трекинга с соблюдением всех ограничений."
    elif result["joint_gain_excluded"]:
        track_en = "The intervals exclude practical tracking gain under the joint criterion."
        track_ru = "Интервалы исключают практический выигрыш по совокупности критериев."
    else:
        track_en = "The practical joint-target gain remains inconclusive at this shutter setting."
        track_ru = "Практический выигрыш от заданий суставов при этих настройках съёмки остался неопределённым."
    if result["headroom_confirmed"]:
        oracle_en = "Exact pose and depth established at least 0.020 px of useful tracking headroom."
        oracle_ru = "Точные поза и глубина подтвердили запас улучшения трекинга не менее 0.020 пикселя."
    else:
        oracle_en = "The exact-pose-and-depth comparison did not establish 0.020 px of tracking headroom."
        oracle_ru = "Сравнение с точной позой и глубиной не подтвердило запас улучшения трекинга в 0.020 пикселя."
    summary = f"""Longer-shutter Go2 evaluation

We locked this comparison before scoring the Go2 test images. It reuses the same {result['seeds']} independent trajectory seeds as the nominal experiment and renders them at 25 ms exposure and 18 ms readout. The causal arms both emit immediately and use the same video model, IMU, and stance data. The supplemental data contain {result['clips']} clips and {result['frames']} frames. The onset comparison has {result['sharp_trackable_points']} eligible nearby tracks.

{track_en} {oracle_en}{raw_en}{compare_en}{timing_en}

Measure | Estimate and simultaneous 95% interval
Joint-target improvement, px at width 192 | {interval(result, TRACKING)}
Exact-pose-and-depth improvement, px at width 192 | {interval(result, ORACLE)}
Tracking retention loss, fraction | {interval(result, LOSSES[0])}
PSNR loss, dB | {interval(result, LOSSES[1])}
Output p95 increase, ms | {interval(result, LOSSES[2])}

A positive tracking difference favors the named arm. A positive loss means that the joint-target arm gave worse quality or took longer. The minimum tracking gain was 0.020 px. The maximum allowed losses were 3 percentage points of retention, 0.10 dB of PSNR and 1 ms of p95 latency. Intervals resample paired seeds within terrain. Dashes indicate an outcome whose inference was withheld for insufficient tracking coverage.

To reproduce the intervals with Python 3 and NumPy, run the following from the package root.

    python optical/replay_optical_headroom.py --experiment optical --output optical-replay.json

To recompute the seed outcomes from the scored data, extract all nominal and optical data volumes. Use the following command from the common package root.

    python optical/analysis-freeze/score_optical_headroom.py --experiment optical --nominal dataset --output optical-full-replay.json


Проверка Go2 с более длинной выдержкой

Мы зафиксировали это сравнение до оценки тестовых кадров Go2. Использовали те же {result['seeds']} независимо записанных прогонов, что и в основном эксперименте, и отрендерили их с выдержкой 25 мс и считыванием 18 мс. Оба каузальных варианта выдают кадр сразу и используют одну модель восстановления, IMU и кинематику опорных лап. В дополнительном наборе {result['clips']} клипов и {result['frames']} кадров. На начале манёвров было {result['sharp_trackable_points']} пригодных близких треков.

{track_ru} {oracle_ru}{raw_ru}{compare_ru}{timing_ru}

Показатель | Оценка и одновременный 95%-й интервал
Выигрыш от заданий суставов, пиксели при ширине 192 | {interval(result, TRACKING)}
Выигрыш от точных позы и глубины, пиксели при ширине 192 | {interval(result, ORACLE)}
Снижение доли сохранённых треков | {interval(result, LOSSES[0])}
Потеря PSNR, дБ | {interval(result, LOSSES[1])}
Прирост задержки p95 на выходе, мс | {interval(result, LOSSES[2])}

Положительная разница в трекинге означает выигрыш указанного варианта. Положительная потеря означает худшее качество или большую задержку у варианта с заданиями суставов. Минимальный выигрыш трекинга составлял 0.020 пикселя. Допустимые потери составляли 3 процентных пункта сохранённых треков, 0.10 дБ PSNR и 1 мс задержки p95. Интервалы рассчитаны по парному ресемплированию прогонов внутри каждого типа поверхности. Прочерк означает, что вывод по метрике не сделан из-за неполного покрытия треками.

Для воспроизведения интервалов достаточно Python 3 и NumPy. Запустите из корня пакета.

    python optical/replay_optical_headroom.py --experiment optical --output optical-replay.json

Для пересчёта показателей отдельных прогонов по оценённым данным распакуйте все тома основного и оптического наборов. Запустите из общего корня пакета.

    python optical/analysis-freeze/score_optical_headroom.py --experiment optical --nominal dataset --output optical-full-replay.json
"""
    (folder / "report.txt").write_text(summary, encoding="utf-8")
    rows = [("Joint-target endpoint gain (px)", TRACKING), ("Exact-pose-and-depth endpoint gain (px)", ORACLE),
            ("Retention loss (fraction)", LOSSES[0]), ("PSNR loss (dB)", LOSSES[1]), ("Output p95 increase (ms)", LOSSES[2])]
    table = "\n".join(" & ".join((label, interval(result, key) if key in result["bounds"] else r"\textemdash{}",
                                 f"{result['thresholds'][key]:.3f}")) + r" \\" for label, key in rows)
    tex = rf"""\subsection{{Supplementary optical comparison}}
At 25\,ms exposure and 18\,ms readout, we scored {result['clips']} clips from the
same {result['seeds']} independent trajectory seeds. {track_en} {oracle_en}
Tracking inference used {result['sharp_trackable_points']:,} nearby sharp-reference tracks. The supplementary comparison shares the independent seed clusters with the nominal test.{raw_en}{compare_en}{timing_en}

\begin{{table}}[ht]
  \centering\small
  \begin{{tabular}}{{lrr}}
    \toprule
    Measure & Estimate and interval & Threshold \\
    \midrule
{table}
    \bottomrule
  \end{{tabular}}
  \caption{{Longer-shutter outcomes with simultaneous 95\% intervals. Gains are measured at width 192. The first two thresholds are minimum gains. The remaining thresholds are maximum acceptable losses.}}
\end{{table}}

\IfFileExists{{optical/figures/optical-headroom.pdf}}{{
  \begin{{figure}}[ht]
    \centering
    \includegraphics[width=\textwidth]{{optical/figures/optical-headroom.pdf}}
    \caption{{Tracking headroom and practical safeguards under the longer shutter setting.}}
  \end{{figure}}
}}{{}}
"""
    (folder / "results.generated.tex").write_text(tex, encoding="utf-8")


def build_paths(args, manifest, artifacts):
    core = []
    add_files(core, args.experiment, "optical", ("plan.json", "render.json", "preregistered.sha256", "run-locked-optical-test.sh",
              "result.json", "dataset-audit.json", "event-pairs.json", "gpu-platform.csv", "run.log", "timing.json", "timing-audit.json", "tracks.json",
              "causal-audit.json"))
    stage = args.experiment / "parallel-render"
    if (stage / "timing-track-exact.sh").is_file():
        add_files(core, stage, "optical/parallel-render", ("verified-render.json", "render-exact.sh", "timing-track-exact.sh", "run.log"))
        if (stage / "first-pairs-verified.json").is_file():
            add_files(core, stage, "optical/parallel-render", ("first-pairs-verified.json",))
        if (stage / "paired-input-audit.json").is_file():
            add_files(core, stage, "optical/parallel-render", ("paired-input-audit.json",))
        if (stage / "timing-exact.sh").is_file():
            add_files(core, stage, "optical/parallel-render", ("timing-exact.sh",))
            add_files(core, stage / "tracking-stage", "optical/parallel-render/tracking-stage",
                      ("track-exact.sh", "verified-tracks.json", "summary.json", "run.log"))
        add_files(core, args.experiment, "optical", ("run-locked-optical-from-render.sh",))
    add_tree(core, args.experiment / "analysis-freeze", "optical/analysis-freeze")
    add_files(core, args.experiment / "dataset", "optical/dataset", ("manifest.json",))
    add_tree(core, artifacts, "optical")
    add_files(core, Path(__file__).parent, "optical", ("replay_optical_headroom.py",))
    add_files(core, args.pilot, "optical/development", ("design.sha256", "exploratory-plan.json", "long-shutter.json",
              "dataset-audit.json", "nominal-summary.json", "long-summary.json", "optical-headroom-summary.json"))
    add_files(core, args.pilot / "long-fit-timing", "optical/development/long-fit-timing", ("manifest.json",))
    return [("optical-core", core), *optical_data_jobs(manifest, args.experiment / "dataset", args.volume_bytes)]


def optical_data_jobs(manifest, dataset, volume_bytes):
    groups = defaultdict(list)
    for row in manifest["clips"]:
        groups[TERRAINS[row["surface"]]].append((dataset / row["clip"], member("optical/dataset/" + row["clip"])))
    jobs = []
    for terrain, entries in sorted(groups.items()):
        jobs.extend((f"optical-{terrain}-{index:02d}", partition)
                    for index, partition in enumerate(shard(entries, volume_bytes), 1))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("experiment", "nominal", "pilot", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--volume-bytes", type=int, default=4_000_000_000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.volume_bytes, args.workers) < 1:
        parser.error("Volume size and worker count must be positive")
    plan = read(args.experiment / "plan.json")
    result = read(args.experiment / "result.json")
    manifest = read(args.experiment / "dataset/manifest.json")
    audit = read(args.experiment / "dataset-audit.json")
    verify_checksums(args.nominal / "freeze", "SHA256SUMS")
    if sha256(args.nominal / "freeze/SHA256SUMS") != plan["original_manifest_sha256"]:
        raise ValueError("Wrong nominal experiment for the optical release")
    if sha256(args.pilot / "optical-headroom-summary.json") != plan["development_probe_sha256"]:
        raise ValueError("The locked development evidence changed")
    expected = len(manifest["clips"]), sum(row["frames"] for row in manifest["clips"])
    if (result["clips"], result["frames"]) != expected or len({row["clip"] for row in manifest["clips"]}) != expected[0]:
        raise ValueError("Rendered optical data do not agree with the verified result")
    if (manifest["smoke"] or manifest["source_protocol_sha256"] != sha256(args.experiment / "render.json")
            or (audit["clips"], audit["frames_by_split"]["confirmation"]) != expected):
        raise ValueError("Optical rendering provenance or coverage differs from the protocol")
    causal = read(args.experiment / "causal-audit.json")
    if (causal["seeds"] != sorted(row["seed"] for row in plan["recordings"])
            or causal["dataset_manifest_sha256"] != sha256(args.experiment / "dataset/manifest.json")
            or causal["motion_modes"] != ["kinematic_sensor_residual", "kinematic_joint_residual"]
            or causal["cases"] != [{"case": plan["nominal_case"], "pose_checks": 6 * result["seeds"]}]
            or causal["total_pose_checks"] != 6 * result["seeds"]):
        raise ValueError("Optical causality audit did not cover both methods on every seed")
    ledger = read(args.experiment / "timing.json")
    checkpoint = args.nominal / "freeze" / "weights" / f"{MODES[0]}.pt"
    if ledger["shared_image_checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("The longer-shutter timing used different image weights")
    timing = audit_timing(ledger, manifest, [plan["nominal_case"]], "confirmation", "covered")
    if timing["frame_timings_checked"] != 2 * expected[1] or timing["independent_seeds"] != result["seeds"]:
        raise ValueError("The timing audit does not cover both methods on every longer-shutter frame")
    (args.experiment / "timing-audit.json").write_text(json.dumps(timing, indent=2) + "\n")
    replay(args.experiment)
    artifacts = args.experiment / "documents"
    contents = ("report.txt", "results.generated.tex", "figures/optical-headroom.png", "figures/optical-headroom.pdf")
    if not args.resume or any(not (artifacts / path).is_file() for path in contents):
        figures = artifacts / "figures"
        figures.mkdir(parents=True, exist_ok=args.resume)
        plot(result, figures)
        input_audit = args.experiment / "parallel-render/paired-input-audit.json"
        tracking_contrast = args.nominal / "release-checks/shutter-tracking-contrast.json"
        write_reports(result, artifacts, read(input_audit) if input_audit.is_file() else None,
                      read(tracking_contrast) if tracking_contrast.is_file() else None, timing)
    archives = make_archives(args.output, build_paths(args, manifest, artifacts), args.workers, args.resume,
                             staged_dir=args.experiment / "dataset-stage")
    write_download_index(args.output, archives, manifest, optical=True)


if __name__ == "__main__":
    main()
