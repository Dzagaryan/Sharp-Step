import os,sys,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'north-star-wide-adc-servo-integration-dev-v1'),str(HERE.parent/'four-stage-rates-live-v1')]
sys.path.append(str(HERE.parent/'four-stage-row-ready-live-v1'))
sys.path.append(str(HERE.parent/'four-stage-subframe-live-v1'))
import native as base
from model_camera import Camera
base.Camera=Camera
base.ROOT=HERE
if __name__=='__main__':
    try:base.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
