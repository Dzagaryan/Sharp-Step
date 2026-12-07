"""Select maneuver frames from issued-command times before scoring images."""

import json

import numpy as np

from transition_pairs import WINDOW_S


def maneuver_windows(row, recordings, times):
    if row["profile"] == "steady":
        return [("steady", np.arange(len(times)))]
    path = recordings / row["motion_source"] / "data/metadata.json"
    run = json.loads(path.read_text())["runs"][row["raw_index"]]
    if run["profile"] != row["profile"]:
        raise ValueError(f"Motion profile does not match {row['clip']}")
    windows = []
    for label, issued in sorted(run["maneuver_issued_s"].items()):
        start, stop = issued + np.asarray(WINDOW_S)
        indices = np.flatnonzero((times >= start) & (times < stop))
        if len(indices):
            windows.append((label, indices))
    if not windows:
        raise ValueError(f"No recorded onset falls in {row['clip']}")
    return windows
