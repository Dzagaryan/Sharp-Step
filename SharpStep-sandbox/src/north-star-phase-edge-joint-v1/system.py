"""Two phase-6 cameras share S shutter/Photon. Only the enhanced-RGB detector differs."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
PHASE_DIR = ROOT.parent / "north-star-phase-live-v1"
EDGE_DIR = ROOT.parent / "north-star-edge-confirm-v1"
sys.path[:0] = [str(PHASE_DIR), str(EDGE_DIR)]
spec = importlib.util.spec_from_file_location("phase_v2_native_collector", PHASE_DIR / "system.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)

import lamp_detector
import mixture
import pixel_detector
from edge import EdgeSignal

THRESHOLD = 16.41097101641468
ARMS = {"S6": .006, "E6": .006}


class JointCamera(native.PhaseCamera):
    def __init__(self, out, seed, assignment, switch, material, receiver):
        if assignment not in ARMS or receiver is not None:
            raise ValueError("Both assigned optical receivers take native sensor measurements only")
        super().__init__(out, seed, "S6", switch, material, None)
        self.joint_assignment = assignment
        assert self.camera_phase_s == self.photon.camera_phase_s == ARMS[assignment]
        assert self.shutter == self.photon.arm == "S"
        assert type(self.classify) is mixture.MixtureDetector
        if assignment == "E6":
            threshold_path = EDGE_DIR / "threshold.json"
            assert json.loads(threshold_path.read_text())["threshold"] == THRESHOLD
            self.classify = pixel_detector.PixelDetector(THRESHOLD)
            assert type(self.classify.edge) is EdgeSignal

    def finish(self):
        super().finish()
        path = self.output / "camera.json"
        camera = json.loads(path.read_text())
        cls = type(self.classify)
        sources = [Path(mixture.__file__), Path(lamp_detector.__file__)]
        if self.joint_assignment == "E6":
            assert self.classify.capture.calls == len(camera["frames"]) == 102
            assert all({"base", "score", "anchor_frame", "decision",
                        "red_component_px", "green_component_px", "estimated_red_fraction",
                        "associated_panel_px"} <= row.keys() for row in camera["frames"])
            sources.extend([Path(pixel_detector.__file__), Path(sys.modules[EdgeSignal.__module__].__file__),
                            EDGE_DIR / "threshold.json"])
        hashes = {source.name: sha256(source.read_bytes()).hexdigest() for source in sources}
        detector_file = Path(sys.modules[cls.__module__].__file__).name
        camera.update(detector=self.joint_assignment, detector_class=cls.__name__,
                      detector_threshold=THRESHOLD if self.joint_assignment == "E6" else None,
                      classifier_sources=hashes, rgb_detector_sha256=hashes[detector_file],
                      base_rgb_detector_sha256=hashes["mixture.py"])
        native.base.write(path, camera)


def main():
    # The frozen phase runner owns the physical recorder, pipe roles, exposure and motor clocks.
    # Its arm name is preserved in case paths, identity and metadata. Both map to S6 optics.
    with patch.object(native, "ROOT", ROOT), patch.object(native, "PHASE", ARMS), \
            patch.object(native, "PhaseCamera", JointCamera):
        native.main()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
