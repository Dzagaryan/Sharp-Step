"""Use the sealed PhysX collector with a common strictly earlier camera grid."""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent/'north-star-phase-live-v1'
sys.path.insert(0, str(PRIOR))
import phase_camera
loader = importlib.util.spec_from_file_location('early_phase_native', PRIOR/'system.py')
native = importlib.util.module_from_spec(loader)
loader.loader.exec_module(native)
PHASE = json.loads((ROOT/'design.json').read_text())['camera_phase_s']


@contextmanager
def active_phase(shift):
    if shift == 0:
        with phase_camera.active_phase(0):
            yield
    else:
        assert shift == -.006
        with patch.object(phase_camera.ActiveServoVision, 'prepare_exposures', phase_camera.shifted_prepare):
            yield


def main():
    with patch.object(native, 'ROOT', ROOT), patch.object(native, 'PHASE', PHASE), \
         patch.object(native, 'active_phase', active_phase), patch.object(phase_camera, 'PHASE', PHASE):
        native.main()


if __name__ == '__main__':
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
