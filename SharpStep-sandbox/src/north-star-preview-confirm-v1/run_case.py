"""One physically executed sibling with a fixed eight millisecond shutter."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "north-star-preview-forks-v1"
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location("native_preview", SOURCE / "run_case.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
native.D = json.loads((ROOT / "design.json").read_text())
native.CFG = native.D["preview"]


class FixedCamera(native.ForkPhoton):
    def choose_after_packet(self, cutoff):
        i = len(self.photon.plan)
        if i == native.CFG["registered_index"]:
            ms, reason = self.strong_sensor_choose(cutoff)
            rows = [
                (
                    r["kind"],
                    r["measured_sim_s"],
                    r["available_sim_s"],
                    r["values_sha256"],
                )
                for r in self.sensor_ledger
                if r["available_sim_s"] <= cutoff + 1e-10
            ]
            self.bus.event(
                "shutter_choice",
                cutoff,
                frame_id=i,
                reference_sim_s=(i + 0.5) / 30,
                chosen_ms=8,
                sensor_shadow_ms=int(ms),
                sensor_shadow_reason=reason,
                strict_sensor_signature=hashlib.sha256(
                    json.dumps(rows, separators=(",", ":")).encode()
                ).hexdigest(),
                strict_sensor_packet_count=len(rows),
                observer_packet=self.observer_plan,
                sensor_family="Frozen S, effective IMU/joint/stance history through lock; no future packet.",
            )
        return 8, "prospectively-fixed-GS8"


if __name__ == "__main__":
    try:
        native.v2.scene_v2.install_renderer()
        native.v2.collect_original = native.fork_collect.collect
        native.v2.photon_paced.collect = native.v2.register_physical_world
        native.v2.photon_paced.LivePhoton = FixedCamera
        native.v2.photon_paced.PacedServo = native.ForkRecorder
        native.v2.photon_paced.main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
