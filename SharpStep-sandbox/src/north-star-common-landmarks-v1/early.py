"""Apply the registered paired-landmark comparison to the two new engineering routes."""
import json

import numpy as np

from landmarks import ROOT, load_inputs, psnr, read, score_anchor


def main():
    source = ROOT.parent / "north-star-early-phase-live-v1"
    design = read(source / "design.json")
    contrasts = [("S0", "Pm6"), ("S0", "Sm6"), ("S0", "P0"), ("Sm6", "Pm6"), ("P0", "Pm6")]
    routes = {}
    for route, branch in design["assignments"]:
        spec, = (s for s in design["clips"] if s["clip_id"] == route)
        data = {arm: load_inputs(source / "cases" / f"{route}-{branch}-{arm}-stop", spec, source / "scores") for arm in design["arms"]}
        assert all(v["prefix"] == data["S0"]["prefix"] for v in data.values())
        routes[route] = {}
        for first, second in contrasts:
            pair = (first, second)
            np.testing.assert_allclose(data[second]["centers"] - data[first]["centers"],
                                       design["camera_phase_s"][second] - design["camera_phase_s"][first], rtol=0, atol=2e-9)
            outcomes = {anchor: score_anchor(data, anchor, pair) for anchor in pair}
            photos = {arm: {clk: psnr(data[arm]["rgb"], data[ref]["sharp"])
                            for clk, ref in (("own", arm), ("nominal", first))} for arm in pair}
            routes[route][f"{first}/{second}"] = dict(anchors=outcomes, photometry=photos)
    (ROOT / "early-result.json").write_text(json.dumps(routes, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
