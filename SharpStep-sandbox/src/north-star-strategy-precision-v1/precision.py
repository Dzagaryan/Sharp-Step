"""Retrospective route-level precision and conditional design sensitivity."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import chi2, nct, t

HERE = Path(__file__).resolve().parent
SLOW = HERE.parent / "four-stage-adaptive-command-slow-live-v1"
FIXED = HERE.parent / "four-stage-fixed10-confirm-v1"
# Source column, favorable direction, threshold, hypothetical true value, unit.
# EPE preservation and EPE superiority are distinct scientific claims.
METRICS = {
    "rgb_gain": ("gain_rgb", 1, 5.0, 8.0, "ms"),
    "motor_gain": ("gain_motor", 1, 5.0, 8.0, "ms"),
    "full_psnr": ("psnr", 1, -.10, 0.0, "dB"),
    "crop_psnr": ("crop", 1, -.10, 0.0, "dB"),
    "epe_preservation": ("epe", -1, .020, 0.0, "px192"),
    "epe_project": ("epe", -1, -.020, -.040, "px192"),
    "retention": ("retention_pp", 1, -3.0, 0.0, "pp"),
}


def design_size(delta, sd, power):
    """Two-sided 95% CI with required bound on one side, Gaussian route differences."""
    if delta <= 0:
        return None

    def passes(n):
        critical = t.ppf(.975, n-1)
        return nct.sf(critical, n-1, math.sqrt(n)*delta/sd) >= power

    left, right = 2, 2
    while not passes(right):
        right *= 2
    while left < right:
        middle = (left+right)//2
        if passes(middle):
            right = middle
        else:
            left = middle+1
    return right


def describe(series, pair, metric, values, sign, boundary, hypothetical, unit):
    n = len(values)
    mu, sd = mean(values), stdev(values)
    half = sd*t.ppf(.975, n-1)/math.sqrt(n)
    # Conditional on normally distributed independent route differences.
    sd_upper90 = sd*math.sqrt((n-1)/chi2.ppf(.1, n-1))
    delta = sign*(hypothetical-boundary)
    return dict(series=series, pair=pair, metric=metric, n=n, unit=unit,
                mean=mu, sd=sd, lower_ci=mu-half, upper_ci=mu+half,
                halfwidth=half, boundary=boundary, hypothetical_mean=hypothetical,
                n80_observed_mean=design_size(sign*(mu-boundary), sd, .80),
                n80_hypothetical=design_size(delta, sd, .80),
                n975_hypothetical=design_size(delta, sd, .975),
                sd_upper90=sd_upper90,
                n80_hypothetical_upper_sd=design_size(delta, sd_upper90, .80),
                count_meeting_point_threshold=sum(sign*(value-boundary)>=0 for value in values),
                loo_low=min((n*mu-value)/(n-1) for value in values),
                loo_high=max((n*mu-value)/(n-1) for value in values))


def main():
    output = []
    sources = []
    for series, directory in (("slow", SLOW), ("fixed10", FIXED)):
        csv_file, result_file = directory/"route-results.csv", directory/"results.json"
        pairs = defaultdict(list)
        with csv_file.open() as stream:
            for row in csv.DictReader(stream):
                pairs[row.get("pair","B-mid/V-mid")].append(row)
        result = json.loads(result_file.read_text())
        sources.extend((csv_file, result_file))
        for pair, rows in pairs.items():
            n = 6 if series=="slow" else 16
            assert len({row["start"] for row in rows}) == len(rows) == n
            assert all(row["engineering"]=="True" for row in rows)
            intervals = result["groups"][pair]["intervals"] if series=="slow" else result["intervals"]
            for metric, (col, sign, boundary, hypothetical, unit) in METRICS.items():
                record = describe(series, pair, metric, [float(row[col]) for row in rows],
                                  sign, boundary, hypothetical, unit)
                published = intervals[col]
                for our,their in [("mean","mean"),("lower_ci","lo"),("upper_ci","hi")]:
                    assert abs(record[our]-published[their])<1.e-8
                output.append(record)
        arms = ["A-MLP", "B-gyro", "V-gyro", "B-shared"] if series=="slow" else ["B-mid","V-mid"]
        for arm in arms:
            cases = [case for k,case in result["cases"].items() if k.endswith("-"+arm)]
            assert len(cases) == n
            values = [c["time"]["applied_ms"] if series=="slow" else c["motor95"] for c in cases]
            output.append(describe(series, arm,"absolute_motor_p95",values,-1,1000/30,30.0,"ms"))
    with (HERE/"precision.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    lines=[]
    for source in sources:
        path = Path("..")/source.parent.name/source.name
        lines.append(f"{hashlib.sha256(source.read_bytes()).hexdigest()}  {path}")
    (HERE/"inputs.sha256").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
