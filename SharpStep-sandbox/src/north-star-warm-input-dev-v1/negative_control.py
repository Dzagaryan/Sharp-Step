"""Paired negative controls for the input manipulation and first scheduled frame."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
design=json.loads((ROOT/"design.json").read_text())
result={}
for clip in design["clips"]:
    key=clip["clip_id"]; ref=None; cases={}
    for mode in design["modes"]:
        for arm in design["arms"]:
            case=ROOT/"cases"/f"{key}-{mode}-{arm}"
            with np.load(case/"vision/native-history.npz") as f:
                digests={}
                for ch in ("telemetry","stance","issued"):
                    mask=f[ch+"_measured_s"]<0
                    value=f[ch+"_values"][mask]
                    digests[ch]=hashlib.sha256(value.tobytes()).hexdigest()
            if ref is None:ref=digests
            p=json.loads((case/"vision/photon-stages.json").read_text())
            f0=p["frames"][0]
            cases[mode+"-"+arm]=dict(prehistory_value_sha=digests,identical_pre_t0=(ref==digests),
                first_integrated_sha=f0["integrated_rgb_sha256"],first_raw_sha=f0["noisy_rgb_sha256"],first_enhanced_sha=f0["enhanced_rgb_sha256"],exposure_ms=f0["exposure_ms"])
    hashes={suffix:len({c[suffix] for c in cases.values()}) for suffix in ("first_integrated_sha","first_raw_sha","first_enhanced_sha")}
    c0=cases["cold-fixed8-photon"]; w0=cases["warm-fixed8-photon"]
    result[key]=dict(equal_native_inputs_across_all_six=all(x["identical_pre_t0"] for x in cases.values()),distinct_first_frame_hashes=hashes,
        unchanged_fixed8_control_first_frame=all(c0[k]==w0[k] for k in ("first_integrated_sha","first_raw_sha","first_enhanced_sha")),
        cases=cases)
(ROOT/"negative-control.json").write_text(json.dumps(result,indent=2)+"\n")
