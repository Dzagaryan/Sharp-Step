"""Print route-level sample sizes for the sustained replication proposal."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2, nct, t

series = json.loads(Path(__file__).with_name("summary.json").read_text())
contrasts = series["paired_primary_vs"]
for comparator, result in contrasts.items():
    gains = np.array([row["epe_gain_px192"] for row in result["by_route"].values()])
    df = len(gains) - 1
    sd = gains.std(ddof=1)
    upper = sd * np.sqrt(df / chi2.ppf(0.2, df))
    print(f"{comparator}: mean {gains.mean():.6f}, SD {sd:.6f}, upper80 SD {upper:.6f}")

sizes = np.arange(2, 10_001)


def required_n(sigma, alpha, *, gain_above_null=None, halfwidth=None):
    critical = t.isf(alpha, sizes - 1)
    if halfwidth is None:
        noncentrality = np.sqrt(sizes) * gain_above_null / sigma
        enough = nct.sf(critical, sizes - 1, noncentrality) >= 0.8
    else:
        enough = critical * sigma / np.sqrt(sizes) <= halfwidth
    return int(sizes[np.flatnonzero(enough)[0]])


print(
    "SD | power discovery .024 vs 0 | joint halfwidth .004 | power .024 vs .020 | power .030 vs .020"
)
for sigma in (0.015, 0.022, 0.035, 0.046):
    print(
        sigma,
        required_n(sigma, 0.05, gain_above_null=0.024),
        required_n(sigma, 0.005, halfwidth=0.004),
        required_n(sigma, 0.005, gain_above_null=0.004),
        required_n(sigma, 0.005, gain_above_null=0.010),
        sep=" | ",
    )
print("Discovery .012 vs 0, SD .046:", required_n(0.046, 0.05, gain_above_null=0.012))
