"""Drive actual actuator commands from returned 384x216 RGB in IsaacLab on CPU."""
import os,sys,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'north-star-wide-adc-servo-integration-dev-v1'))
import native as base
from live_camera import Camera
base.Camera=Camera
base.ROOT=HERE
if __name__=='__main__':
    try:base.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
