"""Recompute the nine-family, paired PSNR comparisons without network weights."""
import csv
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, stdev


def summarize(rows):
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
    if len(by_family) != 9 or any(len(group) != 6 for group in by_family.values()):
        raise ValueError("This protocol requires nine families of six frames.")
    if len({(row["clip"], row["frame"]) for row in rows}) != 54:
        raise ValueError("Clip and frame must identify 54 distinct exposures.")
    columns = [k for k in rows[0] if k not in {"family", "clip", "frame", "input_sha256"}]
    values = {k: [mean(float(r[k]) for r in group) for group in by_family.values()] for k in columns}
    comparisons = [("command_sensor", "sensor"), ("cal_command_sensor", "cal_sensor")]
    comparisons.extend(("cal_command_sensor", k) for k in columns if k not in {"cal_command_sensor", "cal_sensor"})
    print("model,baseline,model_psnr_db,baseline_psnr_db,paired_delta_db,lower_95,upper_95")
    for first, second in comparisons:
        paired = [a - b for a, b in zip(values[first], values[second])]
        estimate = mean(paired)
        # 0.975 quantile of Student's t with 8 degrees of freedom, used in this experiment.
        radius = 2.306004135204166 * stdev(paired) / sqrt(len(paired))
        print(f"{first},{second},{mean(values[first]):.6f},{mean(values[second]):.6f},"
              f"{estimate:.6f},{estimate-radius:.6f},{estimate+radius:.6f}")


if __name__ == "__main__":
    with Path(__file__).with_name("scores.csv").open(newline="") as stream:
        summarize(list(csv.DictReader(stream)))
