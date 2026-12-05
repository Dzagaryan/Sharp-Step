"""Use the frozen full-stream and physical scorer with six explicit optical capabilities."""
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "north-star-window-live-v1"
spec = importlib.util.spec_from_file_location("original_window_score", BASE / "score.py")
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)
scorer.ROOT = ROOT
design = scorer.read(ROOT / "design.json")
scorer.D = design
scorer.SPECS = {row["clip_id"]: row for row in design["clips"]}
sensor = {"imu", "joint", "stance"}
channels = {"S": sensor, "P": sensor, "B": {"cmd"}, "BP": {"cmd"}, "AP": {"cmd", "target"}, "FP": sensor | {"cmd", "target"}}
preview = {"P", "BP", "AP", "FP"}


def live(row):
    route, branch, arm, stimulus = row
    result = scorer.live_cell(row)
    folder = ROOT / "cases" / "-".join(row)
    ingress = scorer.read(folder / "vision/optical-ingress.json")
    bus = scorer.read(folder / "bus.json")
    assert set(ingress["signals"]) == channels[arm]
    assert ("observer" in bus["roles"]) == (arm in preview)
    assert (ingress["telemetry_callbacks"] > 0) == ("imu" in channels[arm])
    # The telemetry callback includes foot contact forces. A separate stance
    # callback is unused in this capture implementation.
    assert ingress["stance_callbacks"] == 0
    if "stance" in channels[arm]:
        assert len(ingress["signals"]["stance"]["t"]) == 349
    result["optical_signals"] = sorted(channels[arm])
    result["preview"] = arm in preview
    return result


def together(rows, calibrations):
    # The original comparator is called C internally. Its inputs, clocks and
    # physical scoring stay identical while varying which arm is the reference.
    contrasts = {}
    for focal in design["arms"]:
        def encode(tag):
            return "C" if tag == focal else tag
        scorer.D = dict(design, arms=[encode(a) for a in design["arms"]])
        result = scorer.summary([dict(row, arm=encode(row["arm"])) for row in rows], calibrations)
        contrasts[focal] = result.pop("C_minus_controls")
        if focal == "FP":
            total = result
    old = "C"
    def rename(d):
        d["FP"] = d.pop(old)
    rename(total["arms"])
    for value in total["by_route"].values():
        rename(value)
    for group in total["deadlines"]:
        rename(group["deadline_results"])
    total["pairwise_advantage_of_focal"] = contrasts
    total["clock_source"] = "../north-star-window-live-v1/scores-clock"
    return total


if __name__ == "__main__":
    folder = ROOT / "scores-live"
    folder.mkdir(exist_ok=True)
    rows = []
    stage = sys.argv[1]
    assert stage in ("live", "summary")
    for row in design["order"]:
        path = folder / ("-".join(row) + ".json")
        if stage == "live":
            scorer.write(path, live(row))
        else:
            rows.append(scorer.read(path))
    if stage == "summary":
        clocks = [scorer.read(BASE / "scores-clock" / ("-".join(map(str, row)) + ".json")) for row in scorer.read(BASE / "design.json")["calibration"]]
        assert len(clocks) == len(design["clips"]) * len(design["branches"]) * len(design["calibration_doses_ms"])
        scorer.write(ROOT / "result.json", together(rows, clocks))
