"""Create publication plots from the locked paired-policy analysis."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from write_command_value_report import CONTROLS


SENSORS = "kinematic_sensor_residual"
JOINT = "kinematic_joint_residual"
COLORS = {SENSORS: "#11698b", JOINT: "#a74418"}
LABELS = {SENSORS: "Video + IMU + stance", JOINT: "Same inputs + joint targets"}
STATUS = {"confirmed_quality": ("o", True), "uncertain_quality": ("o", False), "fails_quality": ("x", False)}


def title_for(report):
    stage = "Independent confirmation" if report["split"] == "confirmation" else "Development calibration"
    return f"{stage} · {report['seed_count']} simulation seeds"


def save(figure, folder, stem):
    for ext in ("png", "pdf"):
        figure.savefig(folder / f"{stem}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def wait_frontier(report, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")
    for mode in (SENSORS, JOINT):
        policies = {name.split("/", 1)[1]: row for name, row in report["policies"].items()
                    if name.startswith(mode + "/")}
        fixed = [row for name, row in policies.items() if not name.startswith("gain_at_least_")]
        fixed.sort(key=lambda row: row["mean"]["per_seed_p95_ms"])
        color = COLORS[mode]
        for ax, outcome in zip(axes, ("endpoint_px_at_192", "psnr_db"), strict=True):
            ax.plot([row["mean"]["per_seed_p95_ms"] for row in fixed], [row["mean"][outcome] for row in fixed],
                    color=color, alpha=.75, linewidth=1.3, label=LABELS[mode])
            for name, row in policies.items():
                if name.startswith("gain_at_least_"):
                    continue
                mark, filled = STATUS[row["quality"]]
                options = {"facecolor": color if filled else "white", "edgecolor": color} if mark == "o" else {"color": color}
                ax.scatter(row["mean"]["per_seed_p95_ms"], row["mean"][outcome], marker=mark, s=36, zorder=3, **options)
            gated = [row for name, row in policies.items() if name.startswith("gain_at_least_")]
            if gated:
                ax.scatter([row["mean"]["per_seed_p95_ms"] for row in gated], [row["mean"][outcome] for row in gated],
                           marker="|", color=color, s=72, alpha=.65)
            ax.grid(alpha=.18)
            ax.set_xlabel("Mean of per-seed p95 output latency (ms)")
    axes[0].set_ylabel("12-frame endpoint error (px at width 192)")
    axes[1].set_ylabel("Mean PSNR (dB)")
    axes[0].set_title("Nearby landmark tracks at maneuver onset", loc="left", fontsize=11)
    axes[1].set_title("Full-frame restoration", loc="left", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    for label, marker, face in (("Comparable quality", "o", "#333333"), ("Quality unresolved", "o", "white"),
                                ("Fails quality margin", "x", "white"), ("Adaptive policy", "|", "white")):
        handle = plt.Line2D([], [], color="#333333", marker=marker, markerfacecolor=face, linestyle="none")
        handles.append(handle)
        labels.append(label)
    axes[1].legend(handles, labels, fontsize=8, loc="best", frameon=False)
    fig.suptitle(title_for(report), ha="left", x=.01, fontsize=14)
    save(fig, folder, "quality-latency")


def matched_wait(report, folder):
    fixed = report["matched_wait"]
    specs = (("endpoint_px_at_192", 1., report["matched_wait_track_gain_threshold_px_at_192"],
              "Tracking improvement (px at width 192)"),
             ("retention", 100., 100 * report["quality_margins"]["retention"], "Retention loss (percentage points)"),
             ("psnr_db", 1., report["quality_margins"]["psnr_db"], "PSNR loss (dB)"))
    names = {"immediate": "0 ms", "fixed_wait": "25 ms"}
    budgets = sorted(fixed, key=lambda name: int(names.get(name, name.removeprefix("wait_")).split("ms")[0]))
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 3.2), layout="constrained")
    for ax, (measure, scale, margin, title) in zip(axes, specs, strict=True):
        bounds = [[fixed[budget][measure][name] * scale for name in ("lower", "estimate", "upper")] for budget in budgets]
        lo, point, hi = np.array(bounds).T
        ax.errorbar(point, np.arange(len(budgets)), xerr=[point - lo, hi - point], color=COLORS[JOINT],
                    marker="o", linestyle="none", markersize=4, capsize=3)
        ax.axvline(0, color="#373737", linewidth=1)
        ax.axvline(margin, color="#696969", linewidth=1, linestyle="--")
        ax.set_xlabel(title, fontsize=9)
        ax.grid(axis="y", alpha=.17)
    axes[0].set_yticks(range(len(budgets)), [names.get(name, name.removeprefix("wait_").replace("ms", " ms"))
                                           for name in budgets])
    axes[0].set_ylabel("Maximum IMU wait")
    axes[0].invert_yaxis()
    fig.suptitle("Joint targets at the same wait budget · simultaneous 95% paired intervals", fontsize=12)
    save(fig, folder, "matched-wait-effects")


def tracking_coverage(frontier, summary, folder):
    counts = sorted((int(seed), count) for seed, count in summary["primary_sharp_trackable_points_by_seed"].items())
    if not counts or [seed for seed, count in counts if count == 0] != sorted(frontier["missing_seeds"]):
        raise ValueError("The withheld decision and tracking coverage do not agree")
    fig, ax = plt.subplots(figsize=(10.8, 4), layout="constrained")
    positions = np.arange(len(counts))
    values = [count for _, count in counts]
    ax.bar(positions, values, color=COLORS[SENSORS], width=.72)
    missing = [index for index, count in enumerate(values) if not count]
    ax.scatter(missing, np.zeros(len(missing)), color=COLORS[JOINT], marker="x", label="No eligible tracks", zorder=3)
    ax.set_xticks(positions, [str(seed) for seed, _ in counts], rotation=90, fontsize=7)
    ax.set_xlabel("Independent simulation seed")
    ax.set_ylabel("Eligible onset tracks")
    ax.set_title("Primary decision withheld under the frozen tracking coverage rule", loc="left")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.18)
    save(fig, folder, "primary-tracking-coverage")


def command_controls(report, folder):
    onset = report["cases"]["10Hz_20ms-wait0"]["covered"]["onsets"]
    estimates = (("near_geometry_px", "Landmark alignment gain (px at width 384)"),
                 ("endpoint_px_at_192", "12-frame tracking gain (px at width 192)"))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.5), layout="constrained")
    for ax, (metric, label) in zip(axes, estimates, strict=True):
        ax.axvline(0, color="#373737", linewidth=1)
        shown = False
        for index, (name, _, _) in enumerate(CONTROLS):
            row = onset.get(name, {}).get(metric)
            if row is None:
                continue
            shown = True
            paired = row["paired_interval_95"]
            color = COLORS[JOINT] if index < 3 else COLORS[SENSORS]
            if paired:
                ax.hlines(index, *paired, color=color, linewidth=1.4)
            ax.scatter(row["mean_improvement"], index, facecolor=color if paired else "white", edgecolor=color, s=32, zorder=3)
        if not shown:
            ax.text(.5, .5, "Insufficient paired observations", transform=ax.transAxes, ha="center", va="center")
        ax.set_xlabel(label)
        ax.grid(axis="y", alpha=.18)
    labels = [label for _, label, _ in CONTROLS]
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].set_ylim(len(labels) - .5, -.5)
    fig.suptitle("Command and timing controls at maneuver onset\nPositive values favor the named arm · pointwise 95% paired intervals",
                 fontsize=12)
    save(fig, folder, "command-timing-controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontier", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study-summary", type=Path, help="Tracking counts for a result withheld by coverage")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    report = json.loads(args.frontier.read_text())
    if report.get("status") == "primary_tracking_coverage_incomplete":
        summary = args.study_summary or args.frontier.with_name("study-summary.json")
        tracking_coverage(report, json.loads(summary.read_text()), args.output)
    else:
        wait_frontier(report, args.output)
        matched_wait(report, args.output)
    intervention_path = args.frontier.with_name("intervention-summary.json")
    if intervention_path.is_file():
        command_controls(json.loads(intervention_path.read_text()), args.output)


if __name__ == "__main__":
    main()
