"""Reuse the exact radiance kernel, matching the source's per-sample quadrature weight."""
from pathlib import Path
import hashlib,subprocess
H=Path(__file__).resolve().parent
src=H.parent/'north-star-radiance-readout-dev-v1/strip_kernel.cpp'
code=src.read_text()
old='+=static_cast<double>(channels[k][j]);'
assert code.count(old)==1
dst=H/'weighted_kernel.cpp'
dst.write_text(code.replace(old,'+=static_cast<double>(channels[k][j])*(1.0/48.0);'))
subprocess.run(['g++','-O3','-mavx2','-ffp-contract=off','-std=c++17','-shared','-fPIC',str(dst),'-o',str(H/'weighted.so')],check=True)
