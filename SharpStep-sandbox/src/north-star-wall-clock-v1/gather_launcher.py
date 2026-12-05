"""Load the bounded AVX2 texture gather before the unchanged paced benchmark."""
import hashlib
import ctypes
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
CTRL=ROOT.parents[1]/'control_gs'
sys.path.insert(0,str(CTRL))

def load():
    import render
    src=ROOT/'scene_avx2_gather.cpp';key=hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    target=Path(tempfile.gettempdir())/f'sharpstep-gs-{os.getuid()}'/f'wall-gather-{key}.so'
    if not target.exists():
        tmp=target.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run(['g++','-O3','-mavx2','-ffp-contract=off','-std=c++17','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
        tmp.replace(target)
    kernel=ctypes.CDLL(str(target)).scene_image;kernel.argtypes=render.load_kernel().argtypes;kernel.restype=None
    return kernel

if __name__=='__main__':
    import concurrent_camera
    concurrent_camera.vector_camera_kernel=load
    runpy.run_path(str(CTRL/'paced_servo.py'),run_name='__main__')
