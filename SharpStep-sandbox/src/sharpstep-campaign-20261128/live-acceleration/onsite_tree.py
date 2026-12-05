"""Direct native application of the fixed numeric tree evaluator at the original 12-tile policy."""
import argparse
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch
import native

def factory(mode):
    if mode!='Accelerated':return native.factory(mode)
    class TreeVariant(native.factory(mode)):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            from trees import FixedTrees
            self.fast.selector=FixedTrees(self.fast.selector)
            self.fast.reg=FixedTrees(self.fast.reg)
    return TreeVariant
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',required=True,choices=['Photon','C','Accelerated']);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--design',type=Path,default=native.PREV/'design.json');p.add_argument('--clip',default='01');p.add_argument('--arm',default='fixed20-photon')
    p.add_argument('--assets',type=Path,default=native.ROOT/'assets/go2-rough')
    args=p.parse_args()
    try:
        with patch.object(native.live.photon_servo,'PhotonServo',factory(args.mode)):
            launcher=native.live.native_servo.run(args)
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
