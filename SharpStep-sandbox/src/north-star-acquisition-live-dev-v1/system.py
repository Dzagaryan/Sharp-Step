"""Execute one registered Go2 stream, sharing the exact restoration across all four arms."""
from contextlib import ExitStack
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
FILTER = RUNS / "north-star-readout-bench-v1"
SHOT = RUNS / "north-star-shot-readout-dev-v1"
LIGHT = RUNS / "north-star-radiance-readout-dev-v1"
spec = importlib.util.spec_from_file_location("earlier_physical_camera", RUNS / "north-star-early-phase-live-v1/system.py")
early = importlib.util.module_from_spec(spec)
spec.loader.exec_module(early)
sys.path[:0] = [str(FILTER), str(SHOT), str(LIGHT)]
import cv2
import photon_servo
import tile_photon_launcher
from optimized import filter_rgb_exact


def main():
    mode, route, branch, arm, kind = sys.argv[1:]
    assert mode == "live"
    modes = json.loads((ROOT / "selected.json").read_text())
    phases = json.loads((ROOT / "design.json").read_text())["camera_phase_s"]
    fast_shot = arm.endswith("x") and modes["shot"]
    fast_light = arm.endswith("x") and modes["radiance"]
    if fast_shot:
        from shot_readout import PreparedTileNoise as noise_class
    else:
        noise_class = tile_photon_launcher.TileNoise

    filters = []
    noise_frames = []
    cameras = []
    photon_thread = {}
    radiance = None

    class ObservedNoise(noise_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            cameras.append(self)

        def acquire(self, linear, index, ms):
            # Only a reference is retained. Compute its digest when physics and timing have ended.
            assert not linear.flags.writeable and linear.dtype.name == "float64"
            noise_frames.append((index, ms, linear))
            return super().acquire(linear, index, ms)

    original_restore = photon_servo.PhotonServo.restored_image
    current = None

    def restore(self, job, gyro):
        nonlocal current
        current = job["index"]
        return original_restore(self, job, gyro)

    def filter_image(raw, light, ms):
        filters.append([current, ms])
        if not photon_thread:
            photon_thread.update(cpu=sorted(os.sched_getaffinity(0)), cv_threads=cv2.getNumThreads(),
                                 rounding=ctypes.CDLL(None).fegetround(), light=light, shape=list(raw.shape))
        return filter_rgb_exact(raw, light, ms)

    native = early.native
    with ExitStack() as stack:
        for module, attr, value in ((native, "ROOT", ROOT), (native, "PHASE", phases), (native, "active_phase", early.active_phase),
                                   (early.phase_camera, "PHASE", phases), (tile_photon_launcher, "TileNoise", ObservedNoise),
                                   (photon_servo, "filter_rgb", filter_image), (photon_servo.PhotonServo, "restored_image", restore)):
            stack.enter_context(patch.object(module, attr, value))
        if fast_light:
            from radiance import accelerated_groups
            radiance = stack.enter_context(accelerated_groups(early.phase_camera.base.WindowCamera))
        native.main()

    assert len(cameras) == 1
    assert filters == [[i, ms] for i, ms, arr in noise_frames]
    assert [i for i, _, _ in noise_frames] == list(range(102))
    data = dict(radiance_enabled=fast_light, shot_enabled=fast_shot, radiance=radiance,
                shot_class=f"{noise_class.__module__}.{noise_class.__name__}", shot_timing=cameras[0].records,
                filter_implementation="optimized.filter_rgb_exact", filter_thread=photon_thread,
                controller_cpu=sorted(os.sched_getaffinity(0)), filter_calls=filters,
                filter_binary_sha=hashlib.sha256((FILTER/"filter.so").read_bytes()).hexdigest(),
                linear_sha256=[hashlib.sha256(arr).hexdigest() for _, _, arr in noise_frames])
    out = ROOT / "cases" / "-".join((route, branch, arm, kind)) / "acquisition-evidence.json"
    out.write_text(json.dumps(data, allow_nan=False)+"\n")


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
