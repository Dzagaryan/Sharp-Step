"""Verify the supplemental timing result and package its raw data and report."""

import argparse
import json
from pathlib import Path

import numpy as np

from check_interleaved_timing import CHECKPOINT, MODES, queued_delivery, summarize
from package_command_value import add_files, make_archives, sha256


def read(path):
    return json.loads(path.read_text())


def verify_rows(rows, clips, fps):
    keys = ("clip", "seed", "terrain", "profile")
    expected = [(row["clip"], row["seed"], row["surface"], row["profile"]) for row in clips]
    if [tuple(row[key] for key in keys) for row in rows] != expected:
        raise ValueError("Measured clips and order differ from the locked timing plan")
    for row, clip in zip(rows, clips, strict=True):
        if row["first_arm"] != MODES[row["seed"] % 2] or set(row["methods"]) != set(MODES):
            raise ValueError(f"Unexpected treatment order or methods: {clip['clip']}")
        ready = np.arange(clip["frames"]) / fps
        for method in row["methods"].values():
            compute, output = (np.asarray(method[key]) for key in ("compute_ms", "output_ms"))
            if compute.shape != ready.shape or output.shape != ready.shape or not np.all(np.isfinite(compute)) or np.any(compute <= 0):
                raise ValueError(f"Missing or invalid per-frame timings: {clip['clip']}")
            expected_output = 1000 * queued_delivery(ready, np.column_stack((compute / 1000, np.zeros_like(compute))))
            np.testing.assert_allclose(output, expected_output, rtol=0, atol=1e-9)
            np.testing.assert_allclose([method["compute_p95_ms"], method["output_p95_ms"]],
                                       [np.quantile(compute, .95), np.quantile(output, .95)], rtol=0, atol=1e-9)


def sequential_subset(nominal, case, clips):
    lookup = {mode: {row["clip"]: row for row in nominal["cases"][case][f"guided_{mode}"]["clips"]} for mode in MODES}
    rows = []
    for clip in clips:
        entry = {"clip": clip["clip"], "seed": clip["seed"], "terrain": clip["surface"], "methods": {}}
        for mode, entries in lookup.items():
            scores = entries[clip["clip"]]
            fields = (("compute_p95_ms", "processing_ms"), ("output_p95_ms", "availability_to_output_ms"))
            if scores["seed"] != clip["seed"] or any(len(scores[key]) != clip["frames"] for _, key in fields):
                raise ValueError(f"Nominal timings cover different data: {clip['clip']}")
            entry["methods"][mode] = {metric: float(np.quantile(scores[key], .95)) for metric, key in fields}
        rows.append(entry)
    return rows


def bounds(result, metric):
    row = result[metric]
    low, high = row["paired_interval_95"]
    return f"{row['mean_difference']:+.3f} [{low:+.3f}, {high:+.3f}]"


def write_report(path, paired, sequential, seeds):
    lines = (
        "SharpStep timing sensitivity",
        f"Both variants restored the same immediate-output clips from {seeds} independent Go2 runs. A checksummed plan picked one clip per run and assigned turns to the two methods on consecutive frames. Timing includes motion estimation, neural restoration, and copying the result back to the CPU. Queueing is replayed on the original frame clock.",
        "Run order | Compute p95 difference (ms) | Output p95 difference (ms)",
        f"Alternating per frame | {bounds(paired, 'compute_p95_ms')} | {bounds(paired, 'output_p95_ms')}",
        f"Original sequential passes on the same clips | {bounds(sequential, 'compute_p95_ms')} | {bounds(sequential, 'output_p95_ms')}",
        "Positive values mean the joint-target method took longer. Entries are equal-run means of per-run differences with pointwise 95% paired intervals. The original locked study provides the quality-matched decision across waiting policies. This immediate-mode comparison checks sensitivity to the order in which latency was measured and to the observed GPU load.",
        "Проверка чувствительности замеров задержки SharpStep",
        f"Оба варианта восстанавливали одни и те же клипы из {seeds} независимых прогонов Go2 с немедленной обработкой. План с контрольной суммой задавал по одному клипу на прогон и чередовал порядок запуска методов на последовательных кадрах. Замер включает оценку движения, восстановление нейросетью и копирование результата на CPU. Время в очереди воспроизведено по исходным меткам кадров.",
        "Порядок запуска | Разница p95 вычисления (мс) | Разница p95 выдачи (мс)",
        f"Чередование на каждом кадре | {bounds(paired, 'compute_p95_ms')} | {bounds(paired, 'output_p95_ms')}",
        f"Исходные последовательные прогоны на тех же клипах | {bounds(sequential, 'compute_p95_ms')} | {bounds(sequential, 'output_p95_ms')}",
        "Положительные значения означают, что метод с заданиями суставов работал дольше. В таблице приведено среднее разностей по прогонам с равным весом и отдельными парными 95%-ми интервалами. Итоговый вывод по всем политикам ожидания при сопоставимом качестве даёт основной эксперимент по зафиксированному протоколу. Эта проверка оценивает, насколько задержка при немедленной обработке чувствительна к порядку замеров и наблюдаемой нагрузке GPU.",
    )
    path.write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def write_manuscript_results(path, paired, sequential, seeds):
    lines = (r"\subsection{Sensitivity to timing order}", "",
             f"We repeated the immediate-output timing measurement with one locked clip from each of {seeds} independent runs. "
             "The ordering of the two methods alternated on consecutive frames. We compared the same clips from the original sequential runs. "
             "Positive differences mean joint targets increased latency. The entries report equal-run mean differences with pointwise "
             r"95\% paired intervals. The original comparison across waiting policies governs the quality-matched decision.", "",
             r"\begin{table}[ht]", r"\centering\small", r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
             r"Execution order & Compute p95 (ms) & Output p95 (ms) \\", r"\midrule",
             f"Alternating by frame & {bounds(paired, 'compute_p95_ms')} & {bounds(paired, 'output_p95_ms')} " + r"\\",
             f"Sequential passes & {bounds(sequential, 'compute_p95_ms')} & {bounds(sequential, 'output_p95_ms')} " + r"\\",
             r"\bottomrule", r"\end{tabular}",
             r"\caption{Joint-target latency minus sensor-baseline latency on the same immediate-output clips.}", r"\end{table}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    args = parser.parse_args()
    folder = args.trial / "timing-sensitivity"
    plan = read(folder / "plan.json")
    result = read(folder / "result.json")
    nominal = read(args.trial / "results/latency-covered.json")
    clips = plan["clips"]
    if (result["case"] != plan["case"] or result["plan_sha256"] != sha256(folder / "plan.json")
            or result["clips"] != len(clips) or result["resamples"] != 4999
            or result["image_checkpoint_sha256"] != nominal["shared_image_checkpoint_sha256"]
            or nominal["shared_image_checkpoint"] != CHECKPOINT):
        raise ValueError("The supplemental timing result does not match the nominal configuration")
    manifest_path = args.trial / "dataset/manifest.json"
    if not manifest_path.is_file():
        manifest_path = args.trial / "results/dataset/manifest.json"
    if sha256(manifest_path) != plan["receiver_manifest_sha256"]:
        raise ValueError("The result references a different receiver dataset")
    fps = read(manifest_path)["protocol"]["fps"]
    verify_rows(result["rows"], clips, fps)
    paired = summarize(result["rows"])
    for metric, stats in paired.items():
        declared = result["paired_intervals"][metric]
        np.testing.assert_allclose([stats["mean_difference"], *stats["paired_interval_95"]],
                                   [declared["mean_difference"], *declared["paired_interval_95"]], rtol=0, atol=1e-12)
    nominal_rows = sequential_subset(nominal, plan["case"], clips)
    sequential = summarize(nominal_rows)
    comparison = {"matched_clip_count": len(clips), "alternating_intervals": paired,
                  "sequential_intervals_on_same_subset": sequential, "sequential_subset_rows": nominal_rows}
    (folder / "nominal-comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    write_report(folder / "report.txt", paired, sequential, len(clips))
    write_manuscript_results(folder / "results.generated.tex", paired, sequential, len(clips))
    entries = []
    add_files(entries, folder, "timing-sensitivity",
              ("result.json", "nominal-comparison.json", "report.txt", "results.generated.tex", "gpu-platform.csv"))
    add_files(entries, Path(__file__).resolve().parent, "timing-sensitivity", (Path(__file__).name,))
    make_archives(folder / "release", [("timing-sensitivity", entries)], workers=1, resume=True)


if __name__ == "__main__":
    main()
