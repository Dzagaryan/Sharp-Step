"""Verify the early/nominal common decision cutoff and authoritative fork execution."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "north-star-preview-forks-v1"
CUT = 1.180
design = json.loads((SOURCE/"design.json").read_text())
audit = json.loads((SOURCE/"audit.json").read_text())
assert audit["preview_mechanism_pass"] and audit["scored"] == 9
evidence = {}
for spec in design["clips"]:
    seed = spec["clip_id"]
    signatures = []
    for branch, yaw in design["preview"]["yaw_magnitudes_rad_s"].items():
        case = SOURCE/"cases"/f"{seed}-{branch}"
        events = json.loads((case/"preview-events.json").read_text())["events"]
        ledger = json.loads((case/"sensor-packet-ledger.json").read_text())["rows"]
        observed = [r for r in ledger if r["available_sim_s"] <= CUT + 1e-8]
        seq = [[r[k] for k in ("kind","measured_sim_s","available_sim_s","values_sha256")] for r in observed]
        signature = hashlib.sha256(json.dumps(seq,separators=(",",":")).encode()).hexdigest()
        signatures.append(signature)
        issued, seen, motor_seen = (next(r for r in events if r["kind"] == kind) for kind in ("issued","observer_received","motor_received"))
        use = next(r for r in events if r["kind"]=="motor_written")
        assert issued["wire_sha256"]==seen["wire_sha256"]==motor_seen["wire_sha256"]
        assert seen["sim_s"] < CUT < use["sim_s"] and abs(use["sim_s"]-1.2) < 1e-8
        assert abs(use["yaw_rad_s"]-yaw)<1e-6 and seen["packet"]["yaw_rad_s"]==yaw
        evidence[f"{seed}-{branch}"]=dict(packets=len(seq),prefix_sha256=signature,received=seen["sim_s"], motor=use["sim_s"],yaw=yaw)
    assert len(set(signatures)) == 1
out = dict(common_commitment_cutoff_s=CUT, all_sources_native_audited=True, cases=evidence)
(ROOT/"prefix.json").write_text(json.dumps(out,indent=2)+"\n")
